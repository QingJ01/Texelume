"""Train the native tail from the preferred photo checkpoint. Original 4x weights are separate."""
import argparse
import copy
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from model import load_checkpoint, lanczos4_kernel, reconstruct, to_native
from runtime import device_for, save_atomic, sha256


def groups(root):
    out = {}
    for row in json.loads((root/"records.json").read_text()):
        key = row["domain"], row.get("severity","degraded")
        stem = row["id"]
        out.setdefault(key,[]).append((root/"lq"/(stem+"."+row.get("lq_ext","jpg")),root/"gt"/(stem+".png")))
    return out


@lru_cache(maxsize=640)
def rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def tensor(items,device):
    return torch.from_numpy(np.stack(items)).permute(0,3,1,2).to(device,torch.float32)/255


def predict(tail,features,src,kernel):
    y = to_native(reconstruct(tail(features),src),kernel)
    y = y + ((y*255).round()/255-y).detach()
    y = torch.lerp(src,y,.5)
    return y + (((255*y+.00001).floor()/255)-y).detach()


def train(args):
    seed = 461217
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(3)
    dev = device_for(args.device)
    net = load_checkpoint(args.photo).to(dev).requires_grad_(False)
    trunk = net.body[:-9]
    tail = net.body[-9:].requires_grad_(True)
    photo = copy.deepcopy(tail).requires_grad_(False)
    weak = load_checkpoint(args.weak).to(dev).requires_grad_(False)
    assert all(torch.equal(a,b) for a,b in zip(trunk.parameters(),weak.body[:-9].parameters()))
    weak_tail = weak.body[-9:]
    kernel = lanczos4_kernel().to(dev)
    opt = torch.optim.AdamW(tail.parameters(),lr=4e-5,weight_decay=.0001)
    old = groups(args.prior)
    new = groups(args.replay)
    start = time.perf_counter()
    args.out.mkdir(exist_ok=True,parents=True)
    for step in range(1,641):
        severity = "clear" if step % 5 == 0 else "degraded"
        picks = [rng.choice(old["text",severity]),rng.choice(old["face",severity]),
                 rng.choice(old["general","degraded"]),rng.choice(new["regular",severity]),
                 rng.choice(new["animation","degraded"]),
                 rng.choice(new["animation" if step%2 else "regular","clear"])]
        x = tensor([rgb(a) for a,b in picks],dev)
        target = tensor([rgb(b) for a,b in picks],dev)
        mask_path = args.masks/picks[1][1].name
        with Image.open(mask_path) as im:
            face = torch.from_numpy(np.array(im)).to(dev,torch.float32)/255
        if rng.randrange(2):
            x,target,face = x.flip([-1]),target.flip([-1]),face.flip([-1])
        with torch.no_grad():
            features = trunk(x)
            preferred = predict(photo,features,x,kernel)
            official = predict(weak_tail,features,x,kernel)
            gray = target[:1].mean(dim=1,keepdim=True)
            stroke = (F.max_pool2d(gray,3,1,1)+F.max_pool2d(-gray,3,1,1)).clamp(0,1)
            weights = torch.ones_like(target[:,:1])
            weights[0] += 2.5*stroke[0]
            weights[1] += 4*face
            weights /= weights.mean(dim=(-2,-1),keepdim=True)
        pred = predict(tail,features,x,kernel)
        err = pred-target
        energy = (err.abs()*weights).mean()
        gx = (err.diff(dim=3).abs()*weights[:,:,:,1:]).mean()
        gy = (err.diff(dim=2).abs()*weights[:,:,1:]).mean()
        # Penalize local reconstruction errors above the better teacher on natural/animation replay.
        local = lambda v: F.avg_pool2d(v.abs().mean(dim=1,keepdim=True),8)
        limit = torch.minimum(local(preferred[3:]-target[3:]),local(official[3:]-target[3:]))
        regression = F.relu(local(err[3:])-limit).mean()
        drift = (pred[2:3]-preferred[2:3]).abs().mean()
        upper = F.max_pool2d(target,3,1,1)
        lower = -F.max_pool2d(-target,3,1,1)
        halo = (F.relu(pred-upper)+F.relu(lower-pred)).mean()
        loss = energy + .34*(gx+gy) + .4*regression + .25*drift + .15*halo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if step == 360:
            for group in opt.param_groups: group["lr"] = 2e-5
        if step % 40 == 0:
            print(step,round(loss.item(),6),round(time.perf_counter()-start,2),flush=True)
        if step in (160,360,640):
            save_atomic(dict(native_tail={k:v.detach().cpu() for k,v in tail.state_dict().items()},
                             base_sha256=sha256(args.photo),upstream_base_sha256=sha256(args.weak),photo_sha256=sha256(args.photo),seed=seed,steps=step,
                             trainable_parameters=sum(v.numel() for v in tail.parameters())),
                        args.out/f"native-{step}.pth")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("photo","weak","prior","replay","masks","out"): ap.add_argument(key,type=Path)
    ap.add_argument("--device",default="cpu",choices=("cpu","mps","cuda"))
    train(ap.parse_args())
