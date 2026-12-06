"""An input-only estimate of whether restoring and re-encoding is worth the original bytes."""

import numpy as np


def features(image, fmt, size, qtable=()):
    # Keep native-frequency details, sample at most five 192px regions on large photographs.
    y=image.convert("L")
    w,h=y.size
    cw,ch=min(192,w),min(192,h)
    origins=list(dict.fromkeys([(0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch),((w-cw)//2,(h-ch)//2)]))
    details=[]
    for x,t in origins:
        a=np.array(y.crop((x,t,x+cw,t+ch)),dtype=np.float32)/255
        a=np.pad(a,((0,max(0,16-a.shape[0])),(0,max(0,16-a.shape[1]))),mode="edge")
        gx,gy=np.abs(np.diff(a,axis=1)),np.abs(np.diff(a,axis=0))
        lap=np.abs(4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:])
        bh,bw=lap.shape[0]//8,lap.shape[1]//8
        block=lap[:bh*8,:bw*8].reshape(bh,8,bw,8).mean(axis=(1,3))
        grad=(np.mean(gx)+np.mean(gy))/2
        boundary=(np.mean(gx[:,(7-x)%8::8])+np.mean(gy[(7-t)%8::8,:]))/2
        details.append([np.log1p(100*grad),np.log1p(100*np.mean(lap)),np.log1p(100*np.std(a)),
                        float(boundary/(grad+.004)),float(np.mean(lap)/(grad+.004)),
                        *np.log1p(100*np.quantile(block,[.1,.5,.9])),
                        float(np.mean(gx<.002)),float(np.mean(gx>.15))])
    stats=np.mean(details,axis=0)
    density=np.log1p(max(0,size-200)/(w*h)*8)
    q=np.log1p(np.mean(qtable)) if len(qtable) else 0.
    return np.array([float(fmt=="JPEG"),float(fmt=="WEBP"),float(fmt=="PNG"),density,q,
                     *stats,density*stats[1],q*stats[1],q*q,density*density,
                     float(fmt=="WEBP")*stats[1],float(fmt=="WEBP")*stats[5]],dtype=float)


def source_info(source):
    fmt=source.format
    qtable=getattr(source,"quantization",{}).get(0,())
    return fmt,qtable
