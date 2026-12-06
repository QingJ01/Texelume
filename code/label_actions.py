"""Measure candidate labels after native-size export, for fitting and sealed evaluation."""
import argparse,io,json,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import load_checkpoint,reconstruct,lanczos4_kernel,to_native
from enhance import load_native
from photo import encoder,within_budget
from restore import image_tensor,tensor_image
from features import source_info
from selector import ACTIONS,STRENGTHS,describe
from eval_pairs import metrics

class Bench:
    def __init__(self,weights,lp_weights,device):
        import lpips
        self.device=device
        photo=load_checkpoint(weights/'Texelume.pth')
        noise=load_native(weights/'Texelume.pth',weights/'Texelume-Denoise.pth')
        assert all(torch.equal(x,y) for x,y in zip(photo.body[:-9].parameters(),noise.body[:-9].parameters()))
        self.trunk=photo.body[:-9].to(device);self.tails=[photo.body[-9:].to(device),noise.body[-9:].to(device)]
        self.kernel=lanczos4_kernel().to(device)
        self.metric=lpips.LPIPS(net='squeeze',version='0.1',verbose=False,model_path=str(lp_weights)).eval()
    @torch.inference_mode()
    def assess(self,src,gt,dest=None):
        with Image.open(src) as im:
            rgb=im.convert('RGB');fmt,q=source_info(im)
        desc=describe(rgb,fmt,src.stat().st_size,q).tolist()
        # Evaluation inputs fit one deployed tile. Larger diagnostics use the production tile path.
        x=image_tensor(rgb).to(self.device)
        w,h=rgb.size
        results=[torch.empty_like(x,device='cpu') for _ in self.tails]
        for y0 in range(0,h,256):
            for x0 in range(0,w,256):
                left,top=max(0,x0-35),max(0,y0-35);right,bottom=min(w,x0+256),min(h,y0+256)
                tile=x[:,:,top:bottom+35,left:right+35];features=self.trunk(tile)
                for out,tail in zip(results,self.tails):
                    v=to_native(reconstruct(tail(features),tile),self.kernel)
                    out[:,:,y0:bottom,x0:right]=v[:,:,y0-top:bottom-top,x0-left:right-left].cpu()
        photo,noise=[tensor_image(v) for v in results]
        imgs=[rgb];sizes=[src.stat().st_size]
        if dest: dest.mkdir(exist_ok=True,parents=True);(dest/('copy'+src.suffix)).write_bytes(src.read_bytes())
        for mode in ACTIONS[1:]:
            blended=Image.blend(rgb,photo if mode.startswith('photo') else noise,STRENGTHS[mode])
            try:blob,_=within_budget(encoder(blended),sizes[0]*2)
            except ValueError:blob=src.read_bytes()
            with Image.open(io.BytesIO(blob)) as im:imgs.append(im.convert('RGB'))
            sizes.append(len(blob))
            if dest:(dest/(mode+'.webp')).write_bytes(blob)
        with Image.open(gt) as im:ref=im.convert('RGB')
        assert ref.size==rgb.size
        def t(im):return image_tensor(im)[0]*2-1
        perceptual_imgs=imgs;perceptual_ref=ref
        if max(ref.size)>768:
            metric_size=tuple(max(1,round(512*n/max(ref.size))) for n in ref.size)
            perceptual_imgs=[im.resize(metric_size,Image.Resampling.LANCZOS) for im in imgs]
            perceptual_ref=ref.resize(metric_size,Image.Resampling.LANCZOS)
        batch=torch.stack([t(i) for i in perceptual_imgs]);ref_t=t(perceptual_ref).unsqueeze(0).expand_as(batch)
        ds=self.metric(batch,ref_t).flatten().tolist()
        for i,d in enumerate(ds):
            if not np.isfinite(d):
                ds[i]=self.metric(batch[i:i+1].contiguous(),ref_t[i:i+1].contiguous()).item()
            if not np.isfinite(ds[i]):
                raise ValueError(f"Non-finite LPIPS for {src} / {ACTIONS[i]}")
        return desc,{k:dict(y=metrics(im,ref)['y'],lp=d,bytes=size) for k,im,d,size in zip(ACTIONS,imgs,ds,sizes)}

def main(a):
    torch.set_num_threads(2);bench=Bench(a.weights,a.lp_weights,a.device);rng=random.Random(42631);rs=[];start=time.perf_counter()
    for root in a.roots:
        records=json.loads((root/'records.json').read_text())
        if a.train and len(records)>1200:
            subset=[]
            for dom in sorted({r['domain'] for r in records}):
                for sev,n in [('clear',48),('degraded',112)]:
                    group=[r for r in records if r['domain']==dom and r.get('severity','degraded')==sev]
                    subset+=rng.sample(group,min(n,len(group)))
            records=subset
        for r in records:
            key=r['id'];src=root/'lq'/(key+'.'+r.get('lq_ext','jpg'));gt=root/'gt'/(key+'.png')
            desc,values=bench.assess(src,gt,a.images/key if a.images else None)
            rs.append(dict(id=key,domain=r['domain'],condition=r.get('condition') or r.get('severity','degraded'),severity=r.get('severity','degraded'),source=r.get('source') or r.get('person') or key,x=desc,actions=values))
            if len(rs)%200==0:print(len(rs),round(time.perf_counter()-start,1),flush=True)
    a.out.write_text(json.dumps(rs,separators=(',',':')));print('done',len(rs),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('weights','lp_weights','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--roots',type=Path,nargs='+',required=True);ap.add_argument('--train',action='store_true');ap.add_argument('--images',type=Path);ap.add_argument('--device',default='mps')
    main(ap.parse_args())
