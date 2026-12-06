"""Train a second, conservative photo tail on native-shaped text after measuring training-only OCR preferences."""
import argparse,io,json,random,subprocess,tempfile,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageFilter
from model import load_checkpoint,lanczos4_kernel
from train import tensor,predict
from eval_pairs import Compare
from photo import within_budget,encoder
from runtime import save_atomic,sha256
from ocr_score import normalize,edit_distance

def main(a):
    torch.set_num_threads(2);rng=random.Random(86431);torch.manual_seed(86431)
    comps=Compare(a.weights,{'prev':a.previous,'new':a.candidate},a.device,include_official=False)
    samples=[];names=('photo','copy','prev','new','sharpen')
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    work=out/'text-training-targets';work.mkdir(exist_ok=True)
    manifest=work/'manifest.json'
    if not manifest.exists():
        records=[];raw_results={}
        with tempfile.TemporaryDirectory() as td:
            todo=[]
            def score():
                if not todo:return
                results=json.loads(subprocess.check_output(['swift',str(Path(__file__).with_name('ocr.swift')),*todo]))
                for r in results:raw_results[Path(r['path']).stem]=normalize(''.join(r['lines']))
                todo.clear()
            for root in a.data:
                for row in json.loads((root/'records.json').read_text()):
                    key=row['id'];ref=root/(key+'.png')
                    with Image.open(ref) as im:
                        gt=im.convert('RGB')
                    gt.thumbnail((768,96),Image.Resampling.LANCZOS)
                    folder=work/key;folder.mkdir(exist_ok=True)
                    low=gt
                    if rng.randrange(4)==0:low=gt.filter(ImageFilter.GaussianBlur(rng.uniform(.35,.8)))
                    src=folder/'low.jpg';low.save(src,quality=rng.choice((40,55,55,65,80)),subsampling=2,optimize=True)
                    with Image.open(src) as f:im=f.convert('RGB')
                    native=comps.predict(im);native['copy']=im;native['sharpen']=native['photo'].filter(ImageFilter.UnsharpMask(radius=.7,percent=65,threshold=2))
                    for n in names:
                        if n=='copy':decoded=im
                        else:
                            b,_=within_budget(encoder(native[n]),2*src.stat().st_size)
                            with Image.open(io.BytesIO(b)) as f:decoded=f.convert('RGB')
                        native[n].save(folder/(n+'.png'))
                        fn=Path(td)/(key+'_'+n+'.png');decoded.resize((decoded.width*3,decoded.height*3),Image.Resampling.BICUBIC).save(fn);todo.append(str(fn))
                    expected=normalize(''.join(row['expected']))
                    records.append(dict(id=key,expected=expected));gt.save(folder/'reference.png')
                    if len(todo)>=155:score()
            score()
        for r in records:
            r['errors']={n:edit_distance(r['expected'],raw_results[r['id']+'_'+n]) for n in names}
            r['best']=min(names,key=lambda k:r['errors'][k])
        manifest.write_text(json.dumps(records,ensure_ascii=False))
    records=json.loads(manifest.read_text())
    from collections import Counter
    print('training preferences',Counter(r['best'] for r in records),flush=True)
    hard=[r for r in records if r['best']!='photo'];keep=[r for r in records if r['best']=='photo']
    photo=load_checkpoint(a.weights/'Texelume.pth').to(a.device).requires_grad_(False);tail=photo.body[-9:].requires_grad_(True);trunk=photo.body[:-9]
    opt=torch.optim.AdamW(tail.parameters(),lr=1.4e-5,weight_decay=.0001);kernel=lanczos4_kernel().to(a.device)
    start=time.perf_counter()
    def t(path):
        with Image.open(path) as f:return tensor([np.array(f.convert('RGB'))],a.device)
    for step in range(1,241):
        loss=0
        for row in (rng.choice(hard or keep),rng.choice(keep),rng.choice(records)):
            path=work/row['id'];low=t(path/'low.jpg');target=t(path/(row['best']+'.png'));y=t(path/'reference.png')
            with torch.no_grad():feat=trunk(low)
            pred=predict(tail,feat,low,kernel);err=pred-target
            loss=loss+(err.abs().mean()+.35*(err.diff(dim=2).abs().mean()+err.diff(dim=3).abs().mean())+.12*(pred-y).abs().mean())/3
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(),1,error_if_nonfinite=True);opt.step()
        if step in (60,140,240):
            save_atomic(dict(native_tail={k:v.detach().cpu() for k,v in tail.state_dict().items()},parent_sha256=sha256(a.weights/'Texelume.pth'),base_sha256=sha256(a.weights/'Texelume.pth'),steps=step,seed=86431),out/f'text-guard{step}.pth')
            print('guard',step,round(loss.item(),6),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('weights','previous','candidate','out'):p.add_argument(k,type=Path)
    p.add_argument('--data',nargs='+',type=Path,required=True);p.add_argument('--device',default='mps')
    main(p.parse_args())
