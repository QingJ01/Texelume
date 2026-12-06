"""Train only the native text tail, initialized from the preferred photo model."""
import argparse,copy,io,json,random,time,unicodedata
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageFilter
from torch.nn import functional as F
from reader.vgg_model import Model
from model import load_checkpoint,lanczos4_kernel
from runtime import sha256,save_atomic
from train import tensor,predict

def prepare(im,rng):
    width=max(4,round(im.width*32/im.height))
    target=im.resize((width,32),Image.Resampling.LANCZOS)
    low=target
    kind=rng.randrange(8)
    if kind in (0,1):low=target.filter(ImageFilter.GaussianBlur(rng.uniform(.35,1.15)))
    if kind==2:
        q=rng.uniform(.55,.85);low=target.resize((max(3,round(width*q)),round(32*q)),Image.Resampling.LANCZOS).resize(target.size,Image.Resampling.BICUBIC)
    if kind!=7:
        buf=io.BytesIO();low.save(buf,'JPEG',quality=rng.randint(32,95),subsampling=2)
        with Image.open(buf) as f:low=f.convert('RGB')
    return np.array(low),np.array(target)

def outputs(reader,images):
    gray=(images*images.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    return reader(gray*2-1,None).log_softmax(2)

def main(a):
    rng=random.Random(49127);torch.manual_seed(49127);torch.set_num_threads(2)
    alphabet=(Path(__file__).parent/'reader/alphabet.txt').read_text()
    ix={c:i+1 for i,c in enumerate(alphabet)}
    assert sha256(a.teacher)==json.loads((Path(__file__).parent/'reader/SOURCE.json').read_text())['sha256']
    reader=Model(1,256,256,len(alphabet)+1)
    reader.load_state_dict({k.removeprefix('module.'):v for k,v in torch.load(a.teacher,map_location='cpu',weights_only=True).items()})
    reader.eval().requires_grad_(False)
    photo=load_checkpoint(a.weights/'Texelume.pth').to(a.device).requires_grad_(False)
    trunk=photo.body[:-9];tail=photo.body[-9:].requires_grad_(True)
    base=copy.deepcopy(tail).requires_grad_(False)
    kernel=lanczos4_kernel().to(a.device)
    opt=torch.optim.AdamW(tail.parameters(),lr=2.2e-5,weight_decay=.0001)
    buckets=defaultdict(list);counts=Counter();allrows={};used=set()
    for dataset in a.data:
        for row in json.loads((dataset/'records.json').read_text()):
            key=row['id'];path=dataset/(key+'.png')
            with Image.open(path) as im:img=im.convert('RGB');w=max(4,round(im.width*32/im.height))
            lab=row['expected'][0];encoded=[]
            for c in lab:
                t=c if c in ix else unicodedata.normalize('NFKC',c)
                if not t or not all(char in ix for char in t):encoded=[];break
                encoded.extend(ix[ch] for ch in t)
            allrows[key]=(img,encoded);buckets[(w+63)//64].append(key)
            counts[row['dataset']]+=1
            counts['pixel_and_distillation']+=1
            counts['with_CTC_transcript']+=bool(encoded)
    def epoch():
        batches=[]
        for ids in buckets.values():
            arr=ids.copy();rng.shuffle(arr)
            batches.extend(arr[i:i+3] for i in range(0,len(arr),3))
        rng.shuffle(batches);return batches
    schedule=[];start=time.perf_counter();a.out.mkdir(exist_ok=True,parents=True)
    print(dict(counts),flush=True)
    for step in range(1,361):
        if not schedule:schedule=epoch()
        ids=schedule.pop();used.update(ids)
        pairs=[prepare(allrows[k][0],rng) for k in ids];widths=[y.shape[1] for _,y in pairs];width=max(widths)
        def pack(index):
            return tensor([np.pad(pair[index],((0,0),(0,width-w),(0,0)),mode='edge') for pair,w in zip(pairs,widths)],a.device)
        low,target=pack(0),pack(1)
        with torch.no_grad():f=trunk(low);preferred=predict(base,f,low,kernel)
        pred=predict(tail,f,low,kernel);losses=[]
        for i,(key,w) in enumerate(zip(ids,widths)):
            # Every loss sees only the real line. No transverse squashing or padded pixels.
            y=target[i:i+1,:,:,:w];out=pred[i:i+1,:,:,:w]
            err=out-y;drift=(out-preferred[i:i+1,:,:,:w]).abs().mean()
            rec=err.abs().mean()+.3*(err.diff(dim=2).abs().mean()+err.diff(dim=3).abs().mean())
            if w>=12:
                with torch.no_grad():ref=outputs(reader,y.cpu())
                post=outputs(reader,out.cpu());length=post.shape[1];label=allrows[key][1]
                recog=F.kl_div(post,ref,log_target=True,reduction='none').sum(2).mean()
                if label and len(label)+sum(i==j for i,j in zip(label,label[1:]))<=length:
                    def ctc(lp):
                        return F.ctc_loss(lp.transpose(0,1).contiguous(),torch.tensor(label),[length],[len(label)],reduction='sum')/len(label)
                    recog=recog+.5*torch.exp(-ctc(ref)).detach()*ctc(post)
                rec=rec+.055*recog.to(a.device)
            losses.append(rec+.25*drift)
        loss=torch.stack(losses).mean();opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(),1,error_if_nonfinite=True);opt.step()
        if step==240:opt.param_groups[0]['lr']=1.1e-5
        if step%40==0:print(step,len(used),round(loss.item(),5),round(time.perf_counter()-start,1),flush=True)
        if step in (120,240,360):
            save_atomic(dict(native_tail={k:v.detach().cpu() for k,v in tail.state_dict().items()},base_sha256=sha256(a.weights/'Texelume.pth'),parent_sha256=sha256(a.weights/'Texelume.pth'),steps=step,examples_seen=len(used),seed=49127),a.out/f'text-{step}.pth')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('weights','teacher','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--data',type=Path,nargs='+',required=True);ap.add_argument('--device',default='mps')
    main(ap.parse_args())
