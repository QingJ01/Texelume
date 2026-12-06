"""Upscale an ordered RGB frame directory with Texelume Plus or official reference models."""
import argparse,os,tempfile
from pathlib import Path
from PIL import Image
import torch
from enhance import OFFICIAL,UPSCALE,original4x
from model import load_checkpoint
from photo import read_photo

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=UPSCALE,default="plus-anime")
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    p.add_argument("--weights",type=Path,default=Path(__file__).resolve().parents[1]/"weights")
    a=p.parse_args()
    frames=sorted(f for f in a.frames.iterdir() if f.is_file() and f.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))
    if not frames:p.error("No input frames")
    if len({f.stem for f in frames})!=len(frames):p.error("Frame stems must be unique")
    a.out.mkdir(parents=True,exist_ok=True)
    if any((a.out/(f.stem+'.png')).exists() for f in frames):p.error("An output frame already exists")
    torch.set_num_threads(3)
    name,depth=UPSCALE[a.mode]
    if not (a.weights/name).is_file():
        if a.mode in OFFICIAL:
            p.error(f"{a.mode} requires a separately supplied upstream checkpoint: {name}")
        p.error(f"Missing Texelume Plus checkpoint: {name}")
    net=load_checkpoint(a.weights/name,depth).to(a.device)
    for src in frames:
        _,image,reason=read_photo(src.read_bytes())
        if reason: p.error(f"{src.name}: {reason}")
        dest=a.out/(src.stem+'.png')
        with tempfile.NamedTemporaryFile(dir=a.out,delete=False) as tmp:
            temp=Path(tmp.name)
            try:
                original4x(net,image).save(tmp,format="PNG")
                tmp.flush();os.link(temp,dest)
            finally:temp.unlink(missing_ok=True)
    print(len(frames),"frames",a.out)
if __name__=='__main__':main()
