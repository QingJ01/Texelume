"""Choose an output from input evidence; no reference or dataset label required."""
import numpy as np
from features import features
ACTIONS=('copy','photo25','photo50','denoise25','denoise50')
STRENGTHS={'photo25':.25,'photo50':.5,'denoise25':.25,'denoise50':.5}

def describe(image,fmt,size,qtable):
    core=features(image,fmt,size,qtable)
    w,h=image.size
    cw,ch=min(w,144),min(h,144)
    locations=list(dict.fromkeys([(0,0),((w-cw)//2,(h-ch)//2),(w-cw,h-ch)]))
    patches=[]
    for x,y in locations:
        a=np.asarray(image.crop((x,y,x+cw,y+ch)).convert('RGB'),np.float32)/255
        a=np.pad(a,((0,max(0,12-ch)),(0,max(0,12-cw)),(0,0)),mode='edge')
        hi=(a[1:,1:]-a[:-1,1:]-a[1:,:-1]+a[:-1,:-1])*.5
        luma=a.mean(2);magnitude=(np.abs(np.diff(luma,axis=0)[:,1:])+np.abs(np.diff(luma,axis=1)[1:,:]))*.5
        z=hi.mean(2);chroma=hi-z[:,:,None]
        edge=np.abs(z);bh,bw=edge.shape[0]//8,edge.shape[1]//8
        region=lambda v:v[:bh*8,:bw*8].reshape(bh,8,bw,8).mean((1,3)).flatten()
        e,mag=region(edge),region(magnitude)
        smooth=e[mag<=np.quantile(mag,.35)]
        corr=(hi[:,:,0]*hi[:,:,1]).mean()/(np.sqrt((hi[:,:,0]**2).mean()*(hi[:,:,1]**2).mean())+1e-9)
        patches.append([*np.log1p(100*np.quantile(e,[.1,.5,.9])),np.log1p(100*smooth.mean()),np.log1p(100*np.abs(chroma).mean()),corr,
                        np.mean(edge>.03),np.mean(magnitude<.004),np.quantile(mag,.9)/(np.quantile(e,.9)+.002)])
    extra=np.asarray(patches)
    return np.concatenate([core,extra.mean(0),extra.min(0),extra.max(0)]).astype('float32')

def predict_values(policy,x):
    total=np.zeros(policy.get("out_dim",len(ACTIONS)-1))
    for tree in policy['trees']:
        i=0
        while tree['l'][i]!=-1:
            i=tree['l'][i] if float(x[tree['f'][i]])<=tree['t'][i] else tree['r'][i]
        total+=np.asarray(tree['v'][i])
    return total/len(policy['trees'])

def pick(scores,copy_margin,noise_margin):
    values=np.array([0.,*scores]);values[1:]-=copy_margin;values[3:]-=noise_margin
    return ACTIONS[int(np.argmax(values))]

def apply_scores(scores,prob,copy_margin,noise_margin,protect,clean_cut=.72,noise_cut=.60,photo_default=False,quant=None,fine_table=0):
    if fine_table and quant is not None and quant[0] and float(quant[4])<=np.log1p(fine_table):
        return 'copy'
    if protect:
        if prob[0]>=clean_cut:return 'copy'
        if prob[1]>=noise_cut:return 'denoise50'
    if photo_default:return 'photo50'
    return pick(scores,copy_margin,noise_margin)

def decide(policy,x):
    prob=predict_values(policy['condition_model'],x)
    return apply_scores(predict_values(policy,x),prob,policy['copy_margin'],policy['noise_margin'],policy['protect'],
                        policy.get('clean_cut',.72),policy.get('noise_cut',.60),policy.get('photo_default',False),x,policy.get('fine_table',0))
