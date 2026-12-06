"""Compare decoded native exports. Choose the checkpoint on validation only."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from enhance import WEAK, load_native
from model import load_checkpoint, lanczos4_kernel, reconstruct, to_native
from photo import STRENGTH, encoder, within_budget
from restore import image_tensor, tensor_image


def read(path): return json.loads(path.read_text())

def metrics(im,gt):
    a = np.asarray(im.convert("RGB"),np.float32)[3:-3,3:-3]
    y = np.asarray(im.convert("L"),np.float32)[3:-3,3:-3]
    yg = np.asarray(gt.convert("L"),np.float32)[3:-3,3:-3]
    residual = y-yg
    def psnr(d): return float(10*np.log10(255**2/max(float((d*d).mean()),1e-8)))
    return dict(y=psnr(residual),rgb=psnr(a-np.asarray(gt,np.float32)[3:-3,3:-3]),
                edge=float((np.abs(np.diff(residual,axis=0)).mean()+np.abs(np.diff(residual,axis=1)).mean())/2))


class Compare:
    def __init__(self,weights,adapters,dev,include_official=True):
        self.device = dev
        self.models = {'photo':load_checkpoint(weights/'Texelume.pth')}
        if include_official:
            self.models['official'] = load_native(weights/WEAK)
        self.models.update({k:load_native(weights/'Texelume.pth',path) for k,path in adapters.items()})
        common = self.models['photo'].body[:-9]
        for m in self.models.values():
            if not all(torch.equal(a,b) for a,b in zip(common.parameters(),m.body[:-9].parameters())):
                raise ValueError("Different feature extractor")
        self.trunk = common.to(dev)
        self.tails = {k:m.body[-9:].to(dev) for k,m in self.models.items()}
        self.kernel = lanczos4_kernel().to(dev)
    @torch.inference_mode()
    def predict(self,image):
        src = image_tensor(image)
        height,width = src.shape[-2:]
        outputs = {k:torch.empty_like(src) for k in self.tails}
        for y in range(0,height,256):
            for x in range(0,width,256):
                right,bottom = min(x+256,width),min(y+256,height)
                left,top = max(0,x-35),max(0,y-35)
                crop = src[:,:,top:bottom+35,left:right+35].to(self.device)
                features = self.trunk(crop)
                for k,tail in self.tails.items():
                    pred = to_native(reconstruct(tail(features),crop),self.kernel).cpu()
                    outputs[k][:,:,y:bottom,x:right] = pred[:,:,y-top:bottom-top,x-left:right-left]
        return {k:Image.blend(image,tensor_image(t),STRENGTH) for k,t in outputs.items()}
    def encoded(self,src):
        with Image.open(src) as im: image = im.convert("RGB")
        cap = 2*src.stat().st_size
        for k,mixed in self.predict(image).items():
            try:
                blob,_ = within_budget(encoder(mixed),cap)
            except ValueError:
                blob = src.read_bytes()
            with Image.open(io.BytesIO(blob)) as out:
                assert out.size == image.size and len(blob)<=cap
                yield k,blob,out.convert("RGB")


def run(args):
    torch.set_num_threads(3)
    models = dict(s.split("=",1) for s in args.adapters)
    compare = Compare(args.weights,{k:Path(v) for k,v in models.items()},args.device)
    rows = []
    args.dest.mkdir(exist_ok=True,parents=True)
    for dataset in args.datasets:
        for r in read(dataset/"records.json"):
            stem = r["id"]
            src = dataset/"lq"/(stem+"."+r.get("lq_ext","jpg"))
            gt_file = dataset/"gt"/(stem+".png")
            with Image.open(gt_file) as im: gt = im.convert('RGB')
            with Image.open(src) as im: raw = metrics(im,gt)
            row = dict(id=stem,domain=r["domain"],source=r.get("source") or r.get("person") or stem,
                       severity=r.get("severity","degraded"),condition=r.get("condition"),bytes=src.stat().st_size,
                       input=raw,methods={})
            for k,blob,out in compare.encoded(src):
                row["methods"][k] = dict(**metrics(out,gt),bytes=len(blob))
                if args.images and (r["domain"]=="face" or (len(rows)%19==0)):
                    dest = args.dest/"examples"/k
                    dest.mkdir(exist_ok=True,parents=True)
                    (dest/(stem+".webp")).write_bytes(blob)
            rows.append(row)
            if len(rows)%50==0: print(len(rows),flush=True)
    (args.dest/"rows.json").write_text(json.dumps(rows,separators=(",",":")))
    if args.select:
        selection = choose(rows,models)
        (args.dest/"selection.json").write_text(json.dumps(selection,indent=2))
        print(selection,flush=True)


def choose(rows,candidates):
    # Before test: require >= -0.05 dB and <= +0.04 edge MAE in animation & regular,
    # versus the preferred photo in BOTH severity strata. Rank the 4 domains equally.
    table = {}
    for k in candidates:
        cells = {}
        for dom in ("animation","regular","text","face"):
            for sev in ("degraded","clear"):
                subset = [r["methods"] for r in rows if (r["domain"],r["severity"])==(dom,sev)]
                cells[dom+"_"+sev] = {m:float(np.mean([s[k][m]-s["photo"][m] for s in subset])) for m in ("y","edge")}
        guard = all(cells[d+"_"+s]["y"]>=-.05 and cells[d+"_"+s]["edge"]<=.04 for d in ("animation","regular") for s in ("degraded","clear"))
        score = np.mean([.8*cells[d+"_degraded"]["y"]+.2*cells[d+"_clear"]["y"] for d in ("animation","regular","text","face")])
        table[k] = dict(cells=cells,score=float(score),guard=guard)
    best = max(table,key=lambda k:(table[k]["guard"],table[k]["score"]))
    return dict(chosen=best,eligible=bool(table[best]["guard"] and table[best]["score"]>0),candidates=table)

if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--datasets",type=Path,nargs="+",required=True)
    ap.add_argument("--adapters",nargs="+",required=True)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--select",action="store_true")
    ap.add_argument("--images",action="store_true")
    run(ap.parse_args())
