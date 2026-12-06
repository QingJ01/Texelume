"""Native enhancement, Texelume Plus (4x), and upstream Real-ESRGAN v3 reference paths."""
import argparse
import io
import json
import math
import os
import tempfile
from pathlib import Path
import torch
from PIL import Image
from model import load_checkpoint
from photo import read_photo, enhance, SUFFIX
from features import source_info
from selector import describe, decide, STRENGTHS
from text_route import choose_text
from restore import image_tensor, tensor_image
from runtime import sha256, device_for
from adaptive_plus import load_adaptive_plus
from texelume_archs import load_texelume_model, run_tiled

ROOT = Path(__file__).resolve().parents[1]
WEAK = 'realesr-general-wdn-x4v3.pth'
OFFICIAL = {'general4x':('realesr-general-x4v3.pth',32),'weak4x':(WEAK,32),'anime4x':('realesr-animevideov3.pth',16)}
PLUS = {
    'plus': ('Texelume-Plus-Photo.pth', 'Texelume-Plus-Photo-S1.pth'),
    'plus-photo': ('Texelume-Plus-Photo.pth', 'Texelume-Plus-Photo-S1.pth'),
    'plus-anime': ('Texelume-Plus-Anime.pth', 'Texelume-Plus-Anime-S1.pth'),
    'plus-text': ('Texelume-Plus-Text.pth', None),
}
PRO = {
    'pro': ('Texelume-Pro-Photo.pth', 'Texelume-Pro-Photo-S1.pth'),
    'pro-photo': ('Texelume-Pro-Photo.pth', 'Texelume-Pro-Photo-S1.pth'),
    'pro-anime': ('Texelume-Pro-Anime.pth', 'Texelume-Pro-Anime-S1.pth'),
}
UPSCALE = {**PLUS, **PRO, **OFFICIAL}

def load_native(base,adapter=None):
    net = load_checkpoint(base)
    if adapter is not None:
        payload = torch.load(adapter,map_location="cpu",weights_only=True)
        if payload["base_sha256"] != sha256(base):
            raise ValueError("Adapter was trained against a different base checkpoint.")
        net.body[-9:].load_state_dict(payload["native_tail"],strict=True)
    return net

@torch.inference_mode()
def original4x(model,image,tile=192):
    if tile < 1:
        raise ValueError("Tile size must be positive")
    source = image_tensor(image)
    height,width = source.shape[-2:]
    dev = next(model.parameters()).device
    overlap = (len(model.body)+1)//2
    # Convert individual tiles on the GPU before assembling; bounds host memory on large photos.
    output = Image.new("RGB",(width*4,height*4))
    for y in range(0,height,tile):
        for x in range(0,width,tile):
            right,bottom = min(x+tile,width),min(y+tile,height)
            left,top = max(0,x-overlap),max(0,y-overlap)
            crop = source[:,:,top:bottom+overlap,left:right+overlap].to(dev)
            high = model(crop)[:,:,(y-top)*4:(bottom-top)*4,(x-left)*4:(right-left)*4]
            output.paste(tensor_image(high.cpu()),(x*4,y*4))
    return output

def route(src,policy):
    fmt,rgb,reason=read_photo(src)
    if rgb is None:return "copy",reason
    with Image.open(io.BytesIO(src)) as im:_,table=source_info(im)
    action=decide(policy,describe(rgb,fmt,len(src),table))
    return action,"selector: "+action

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path)
    ap.add_argument("--mode",choices=["mini","auto1x","native","text","text-experimental","text-fixed","face","photo","original1x","plus-auto",*UPSCALE],default="auto1x")
    ap.add_argument("--out-dir",type=Path,default=Path("enhanced"))
    ap.add_argument("--weights",type=Path,default=ROOT/"weights")
    ap.add_argument("--max-ratio",type=float,default=2.)
    ap.add_argument("--dni",type=float,default=None,help="Optional manual DNI strength (0.0..1.0) for mini, plus, plus-auto, pro")
    ap.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    args = ap.parse_args()
    torch.set_num_threads(3)
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dev = device_for(device)
    if not math.isfinite(args.max_ratio) or args.max_ratio < 1:
        ap.error("--max-ratio must be finite and at least 1")
    src = args.input.read_bytes()
    mode = args.mode
    if mode in OFFICIAL or mode == "original1x":
        upstream = OFFICIAL[mode][0] if mode in OFFICIAL else WEAK
        if not (args.weights / upstream).is_file():
            ap.error(f"{mode} requires a separately supplied upstream checkpoint: {upstream}")
    if mode == "mini":
        mini_ckpt = args.weights / "Texelume-Mini-1x.pth"
        anchor_ckpt = args.weights / "Texelume-Mini-1x-S1.pth"
        if mini_ckpt.is_file():
            fmt, rgb, reason = read_photo(src)
            if rgb is None:
                data, status = src, "copy: " + reason
            else:
                net, arch_name, _ = load_texelume_model(mini_ckpt, dev, anchor_path=anchor_ckpt, dni=args.dni)
                restored = run_tiled(net, rgb, scale=1, tile=384, overlap=32)
                from photo import encoder, within_rd_budget
                budget = math.floor(len(src) * args.max_ratio)
                data, quality = within_rd_budget(encoder(restored), restored, budget)
                fmt = "WEBP"
                status = f"Texelume Mini ({arch_name}) WebP-RD {quality}"
        else:
            # Backward-compatible minimal-size RD-Codec path until Texelume-Mini-1x.pth is installed
            def net():
                return load_checkpoint(args.weights / "Texelume.pth").to(dev)
            data, fmt, detail = enhance(src, net, args.max_ratio, 0.75, minimal_size=True)
            status = "Texelume Mini (compat) " + detail
    elif mode == "plus-auto" or mode in UPSCALE:
        _,image,reason = read_photo(src)
        if reason:
            ap.error("Plus/Pro/4x needs an opaque, supported still frame: "+reason)
        if mode == "plus-auto":
            net, status = load_adaptive_plus(args.weights, image, dev, dni_override=args.dni)
            result = original4x(net,image)
        elif mode in OFFICIAL:
            filename,depth = OFFICIAL[mode]
            net = load_checkpoint(args.weights/filename,depth).to(dev)
            status = "original 4x"
            result = original4x(net,image)
        else:
            filename, anchor_name = (PLUS if mode in PLUS else PRO)[mode]
            ckpt = args.weights / filename
            if not ckpt.is_file():
                ap.error(f"Missing checkpoint: {ckpt}")
            anchor = (args.weights / anchor_name) if anchor_name else None
            net, arch_name, scale = load_texelume_model(ckpt, dev, anchor_path=anchor, dni=args.dni)
            tier = "Texelume Pro" if mode in PRO else "Texelume Plus"
            status = f"{tier} ({arch_name})"
            result = run_tiled(net, image, scale=scale, tile=192 if "rrdb23" in arch_name else 256, overlap=24)
        fmt = "PNG"
    else:
        action=None
        text_choice=None
        if mode=="text-experimental":
            _,rgb,_=read_photo(src)
            if rgb is not None:
                text_choice=choose_text(json.loads((args.weights/"Texelume-Text-Policy.json").read_text()),rgb)
        if mode=="auto1x":
            action,status=route(src,json.loads((args.weights/"Texelume-Selector.json").read_text()))
        if action=="copy":
            with Image.open(io.BytesIO(src)) as im:fmt=im.format
            data=src
        else:
            def net():
                if mode in ("photo","text") or text_choice=="photo" or (action and action.startswith("photo")):
                    return load_checkpoint(args.weights/"Texelume.pth").to(dev)
                if mode=="original1x":adapter=None
                elif mode=="text-experimental":adapter=args.weights/("Texelume-Text-"+text_choice+".pth")
                elif mode=="text-fixed":adapter=args.weights/"Texelume-Text-Fixed.pth"
                elif mode=="face":adapter=args.weights/"Texelume-Face.pth"
                else:adapter=args.weights/"Texelume-Denoise.pth"
                base = args.weights / (WEAK if mode == "original1x" else "Texelume.pth")
                return load_native(base,adapter).to(dev)
            data,fmt,detail=enhance(src,net,args.max_ratio,STRENGTHS[action] if action else .5)
            status=((action or text_choice)+" " if action or text_choice else "")+detail
    args.out_dir.mkdir(parents=True,exist_ok=True)
    dest = args.out_dir/(args.input.stem+"."+mode+SUFFIX[fmt])
    with tempfile.NamedTemporaryFile(dir=args.out_dir,delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            if mode == "plus-auto" or mode in UPSCALE: result.save(tmp,format="PNG")
            else: tmp.write(data)
            tmp.flush()
            os.link(temp,dest)
        finally:
            temp.unlink(missing_ok=True)
    print(status,dest,dest.stat().st_size)
if __name__ == "__main__": main()
