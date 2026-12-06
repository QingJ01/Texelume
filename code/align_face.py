import numpy as np
def matrix(face,w,h):
    points=face['points']
    anchors=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])
    def px(region):return np.array([[x*w,(1-y)*h] for x,y in points[region]])
    eyes=sorted((px(k).mean(0) for k in ('leftEye','rightEye')),key=lambda p:p[0])
    nose=px('nose');lips=px('outerLips')
    source=np.array([*eyes,nose[np.argmax(nose[:,1])],lips[np.argmin(lips[:,0])],lips[np.argmax(lips[:,0])]])
    design=[];target=[]
    for (x,y),(u,v) in zip(source,anchors):
        design.extend(([x,-y,1,0],[y,x,0,1]));target.extend((u,v))
    c,s,tx,ty=np.linalg.lstsq(design,target,rcond=None)[0]
    return np.array([[c,-s,tx],[s,c,ty]])
