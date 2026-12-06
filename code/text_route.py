"""Decide whether a text crop is a good candidate for the Latin-text preset."""
import numpy as np
from PIL import Image

def descriptor(image):
    gray=image.convert('L')
    # Use proportional character statistics before computing a fixed-size signature.
    a=np.asarray(gray.resize((max(4,min(512,round(32*gray.width/gray.height))),32),Image.Resampling.BILINEAR),np.float32)/255
    dx=np.abs(np.diff(a,axis=1));dy=np.abs(np.diff(a,axis=0))
    v=dx.mean(0);h=dy.mean(1)
    def pooled(vec,bins):
        return np.interp(np.linspace(0,len(vec)-1,bins),np.arange(len(vec)),vec)
    return np.concatenate([[np.log1p(gray.width/gray.height),np.log1p(gray.height),dx.mean(),dy.mean(),a.std()],
                           pooled(h,16),pooled(v,12),np.quantile(v,[.05,.25,.5,.75,.95]),np.quantile(h,[.05,.25,.5,.75,.95])]).astype('float32')

def latin_score(policy,img):
    x=descriptor(img);values=[]
    for tree in policy['trees']:
        i=0
        while tree['l'][i]!=-1:
            i=tree['l'][i] if float(x[tree['f'][i]])<=tree['t'][i] else tree['r'][i]
        values.append(tree['v'][i][0])
    return float(np.mean(values))
def choose_text(policy,img):
    if policy['hi']==policy['lo']:return policy['lo']
    return policy['hi'] if latin_score(policy,img)>=policy['threshold'] else policy['lo']
