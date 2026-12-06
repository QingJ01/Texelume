import argparse,torch
from pathlib import Path
from model import load_checkpoint
from runtime import save_atomic
def mix(weights,adapter,out,alpha):
    base=load_checkpoint(weights/'Texelume.pth').body[-9:].state_dict()
    payload=torch.load(adapter,map_location='cpu',weights_only=True)
    payload['native_tail']={k:torch.lerp(base[k],v,alpha) for k,v in payload['native_tail'].items()}
    payload['interpolation']=alpha;save_atomic(payload,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    for label,alpha in [('light',.12),('mid',.28),('half',.50)]:
        mix(a.root/'weights',a.root/'run/text-240.pth',a.root/'run'/('text-'+label+'.pth'),alpha)
