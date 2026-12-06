"""Check released 4x modes against an independently instantiated official architecture."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from enhance import OFFICIAL, original4x
from model import load_checkpoint
from runtime import sha256
from restore import image_tensor

@torch.inference_mode()
def check(a):
    # Registry registration is immaterial to forward inference and requires BasicSR.
    upstream=a.arch.read_text().replace('from basicsr.utils.registry import ARCH_REGISTRY','').replace('@ARCH_REGISTRY.register()','')
    ns={}
    exec(compile(upstream,str(a.arch),"exec"),ns)
    torch.set_num_threads(2)
    rows=[]
    photos=sorted(a.nature.glob('*.jpg'))[:3]
    paths=sorted(a.frames.glob('*/*.png'))+photos
    dev=a.device
    for mode,(name,depth) in OFFICIAL.items():
        path=a.weights/name
        stock=ns['SRVGGNetCompact'](num_conv=depth).eval().to(dev)
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        original=ckpt.get('params_ema',ckpt.get('params'))
        stock.load_state_dict(original,strict=True)
        net=load_checkpoint(path,depth).to(dev)
        for i,src in enumerate(paths):
            with Image.open(src) as im:
                image=im.convert("RGB")
                image.thumbnail((192,192),Image.Resampling.LANCZOS)
            x=image_tensor(image).to(dev)
            ref=stock(x)
            delta=float((ref-net(x)).abs().max())
            pixels=ref[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
            got=np.asarray(original4x(net,image,192))
            diff=int(np.count_nonzero(np.any(got!=pixels,axis=2)))
            assert delta==0 and diff==0,(src,mode,delta,diff)
            row=dict(mode=mode,source=src.parent.name+'/'+src.name,max_forward_delta=delta,changed_pixels=diff)
            if i in (0,len(paths)-1):
                tiled=np.asarray(original4x(net,image,96))
                row["tile96_vs_full_max_levels"]=int(np.max(np.abs(tiled.astype('int16')-pixels)))
                row["tile96_vs_full_changed_pixels"]=int(np.count_nonzero(np.any(tiled!=pixels,axis=2)))
                # Full-frame and patch convolution kernels may round differently. Compare identical tiling as well.
                class Wrap(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.body=stock.body
                    def forward(self,x): return stock(x)
                assert np.array_equal(tiled,np.asarray(original4x(Wrap(),image,96)))
                row["tile96_vs_reference_same_tiles_changed_pixels"]=0
            rows.append(row)
        print(mode,len(paths),'verified',flush=True)
    a.out.write_text(json.dumps(dict(weights={k:sha256(a.weights/v[0]) for k,v in OFFICIAL.items()},architecture_sha256=sha256(a.arch),device=dev,rows=rows),indent=1))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ("weights","arch","frames","nature","out"): ap.add_argument(k,type=Path)
    ap.add_argument("--device",default="cpu")
    check(ap.parse_args())
