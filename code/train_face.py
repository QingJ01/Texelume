"""Train a portrait-specific tail with a frozen identity embedding and eye/nose/lip supervision."""
import argparse,copy,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from align_face import matrix
from model import load_checkpoint,lanczos4_kernel
from runtime import save_atomic,sha256
from train import rgb,tensor,predict

class Scale(nn.Module):
    def __init__(self,value,op):
        super().__init__();self.register_buffer('value',value);self.op=op
    def forward(self,x):return x-self.value if self.op=='Sub' else x*self.value
def sface_graph(path):
    import onnx
    from onnx import numpy_helper
    graph=onnx.load(path).graph
    weights={v.name:torch.from_numpy(numpy_helper.to_array(v).copy()).float() for v in graph.initializer}
    layers=[];prev=graph.input[0].name
    for node in graph.node:
        assert node.input[0]==prev
        prev=node.output[0];op=node.op_type
        data=[weights[k] for k in node.input[1:]]
        attr={v.name:onnx.helper.get_attribute_value(v) for v in node.attribute}
        if op in ('Sub','Mul'):layer=Scale(data[0],op)
        elif op=='Conv':
            w=data[0];g=attr['group']
            layer=nn.Conv2d(w.shape[1]*g,w.shape[0],w.shape[2:],attr['strides'],attr['pads'][:2],attr['dilations'],g,bias=False)
            layer.weight=nn.Parameter(w)
        elif op=='BatchNormalization':
            w,b,mean,var=data
            layer=(nn.BatchNorm1d if node.name=='fc1' else nn.BatchNorm2d)(len(w),eps=attr['epsilon'])
            layer.weight=nn.Parameter(w);layer.bias=nn.Parameter(b)
            layer.running_mean.copy_(mean);layer.running_var.copy_(var)
        elif op=='PRelu':
            layer=nn.PReLU(data[0].numel());layer.weight=nn.Parameter(data[0].flatten())
        elif op=='Dropout':layer=nn.Identity()
        elif op=='Flatten':layer=nn.Flatten(1)
        elif op=='Gemm':
            assert attr['transB']==1 and attr['transA']==0 and attr['alpha']==attr['beta']==1
            w,b=data;layer=nn.Linear(w.shape[1],w.shape[0]);layer.weight=nn.Parameter(w);layer.bias=nn.Parameter(b)
        else:raise ValueError(op)
        layers.append(layer)
    return nn.Sequential(*layers).eval().requires_grad_(False)

def verify(net,path):
    import cv2
    img=np.random.default_rng(519).integers(0,256,(112,112,3),dtype='uint8')
    raw=cv2.FaceRecognizerSF.create(str(path),"").feature(cv2.cvtColor(img,cv2.COLOR_RGB2BGR)).ravel()
    got=net(torch.from_numpy(img.copy()).permute(2,0,1)[None].float())[0].numpy()
    cosine=float(np.dot(raw,got)/(np.linalg.norm(raw)*np.linalg.norm(got)))
    assert cosine>.99999,cosine
    print('SFace conversion cosine',cosine,flush=True)

def training_grid(face):
    affine=matrix(face,112,112)
    inv=np.linalg.inv(np.vstack((affine,[0,0,1])))
    y,x=np.mgrid[:112,:112]
    coords=inv@np.stack((x,y,np.ones_like(x))).reshape(3,-1)
    return torch.from_numpy(np.moveaxis(coords[:2].reshape(2,112,112),0,-1).astype('float32')*(2/111)-1)

def main(a):
    torch.set_num_threads(3);torch.manual_seed(63013);rng=random.Random(63013)
    if sha256(a.recognizer)!='0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79':raise ValueError('Unexpected SFace weights')
    identity=sface_graph(a.recognizer);verify(identity,a.recognizer);identity.to(a.device)
    net=load_checkpoint(a.weights/'Texelume.pth').to(a.device).requires_grad_(False)
    trunk=net.body[:-9];tail=net.body[-9:].requires_grad_(True);teacher=copy.deepcopy(tail).requires_grad_(False)
    opt=torch.optim.AdamW(tail.parameters(),lr=2e-5,weight_decay=.0001);kernel=lanczos4_kernel().to(a.device)
    eligible={r['id']:r for r in json.loads((a.data/'records.json').read_text()) if r['domain']=='face' and r.get('severity','degraded')=='degraded'}
    grids={r['id']:training_grid(max(r['faces'],key=lambda f:f['box'][2]*f['box'][3])) for r in json.loads((a.masks/'points.json').read_text()) if r['faces'] and r['id'] in eligible}
    groups=[[k for k in grids if k.startswith('ffhq-')],[k for k in grids if not k.startswith('ffhq-')]]
    start=time.perf_counter()
    for step in range(1,241):
        ids=[rng.choice(groups[0]),rng.choice(groups[0]),rng.choice(groups[1])]
        low=tensor([rgb(a.data/'lq'/(k+'.jpg')) for k in ids],a.device)
        gt=tensor([rgb(a.data/'gt'/(k+'.png')) for k in ids],a.device)
        grid=torch.stack([grids[k] for k in ids]).to(a.device)
        regions=[]
        for k in ids:
            with Image.open(a.masks/(k+'.png')) as im:regions.append(np.array(im))
        sal=1+3*torch.from_numpy(np.stack(regions)).to(a.device)[:,None]/255
        def embed(img):
            return F.normalize(identity(F.grid_sample(img,grid,align_corners=True)*255),dim=1)
        with torch.no_grad():
            feat=trunk(low);base=predict(teacher,feat,low,kernel);ref=embed(gt)
        out=predict(tail,feat,low,kernel)
        err=out-gt
        dist=1-(embed(out)*ref).sum(1).mean()
        structure=(err.diff(dim=3).abs()*sal[:,:,:,1:]).mean()+(err.diff(dim=2).abs()*sal[:,:,1:,:]).mean()
        loss=(err.abs()*sal).mean()+.3*structure+.27*dist+.35*(out-base).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(tail.parameters(),1,error_if_nonfinite=True);opt.step()
        if step%40==0:print(step,round(loss.item(),5),round(time.perf_counter()-start,1),flush=True)
    save_atomic(dict(native_tail={k:v.detach().cpu() for k,v in tail.state_dict().items()},base_sha256=sha256(a.weights/'Texelume.pth'),
                     parent_sha256=sha256(a.weights/'Texelume.pth'),steps=240,seed=63013),a.out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('data','weights','masks','recognizer','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--device',default='cpu')
    main(ap.parse_args())
