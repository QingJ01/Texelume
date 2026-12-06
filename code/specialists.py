"""Score the same files and output encoding across original-native, preferred photo and trained native."""
import argparse
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image,ImageFilter
from eval_pairs import Compare,read

def save_jpeg(src,dst,face=False):
    with Image.open(src) as im:
        image=im.convert('RGB')
        if face: image=image.filter(ImageFilter.GaussianBlur(.9))
        image.save(dst,quality=55,subsampling=2,optimize=True)

def iou(a,b):
    w=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    h=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    return w*h/(a[2]*a[3]+b[2]*b[3]-w*h)

def nme(g,d):
    if not(g and d):return None
    ref=max(g,key=lambda f:f['box'][2]*f['box'][3])
    match=max(d,key=lambda f:iou(f['box'],ref['box']))
    if iou(ref['box'],match['box'])<.3:return None
    pts,est=ref['points'],match['points']
    if any(len(v)!=len(est[k]) for k,v in pts.items()):return None
    norm=np.linalg.norm(np.mean(pts['leftEye'],axis=0)-np.mean(pts['rightEye'],axis=0))
    if norm<1e-8:return None
    err=np.concatenate([np.linalg.norm(np.asarray(est[k])-v,axis=1) for k,v in pts.items()])
    return float(100*err.mean()/norm)

def main(a):
    torch.set_num_threads(3)
    models=Compare(a.weights,{'trained':a.adapter},a.device)
    root=a.dest
    root.mkdir(exist_ok=True,parents=True)
    groups=[('old-zh',a.prior/'ctr-test','ctr-test'),('old-latin',a.prior/'textzoom','textzoom'),
            ('new-zh',a.source/'new-zh',None),('new-latin',a.source/'new-latin',None),('new-face',a.source/'new-face',None)]
    face_inputs=[]
    jobs=[]
    for key,folder,old in groups:
        rs=read(folder/'records.json')
        case=root/key
        for method in ('input','official','photo','trained'): (case/method).mkdir(exist_ok=True,parents=True)
        for r in rs:
            stem=r['id']
            gt=folder/(stem+'.png')
            src=case/'input'/(stem+'.jpg')
            if old:
                shutil.copyfile(a.old_ocr/old/'input'/(stem+'.jpg'),src)
            else: save_jpeg(gt,src,face=key=='new-face')
            for k,blob,_ in models.encoded(src): (case/k/(stem+'.webp')).write_bytes(blob)
            if key=='new-face':
                for k,f in [('gt',gt),('input',src),*[(m,case/m/(stem+'.webp')) for m in ('official','photo','trained')]]:
                    face_inputs.append(dict(id=stem,method=k,path=str(f.resolve())))
        if key!='new-face':
            jobs.append(subprocess.Popen([sys.executable,str(Path(__file__).with_name('ocr_score.py')),str(folder/'records.json'),str(case)]))
    if a.paired:
        old=a.prior/'data/test'
        for r in read(old/'records.json'):
            if r['domain']!='face' or r.get('severity','degraded')!='degraded':continue
            stem=r['id']
            for k,f in [('gt',old/'gt'/(stem+'.png')),('input',old/'lq'/(stem+'.jpg')),*[(m,a.paired/'examples'/m/(stem+'.webp')) for m in ('official','photo','trained')]]:
                assert f.exists(),f
                face_inputs.append(dict(id=stem,method=k,path=str(f.resolve())))
    (root/'face-inputs.json').write_text(json.dumps(face_inputs))
    subprocess.run(['swift',str(Path(__file__).with_name('face_landmarks.swift')),str(root/'face-inputs.json'),str(root/'landmarks.json')],check=True)
    det=defaultdict(dict)
    for row in read(root/'landmarks.json'):det[row['id']][row['method']]=row['faces']
    out={}
    for stem,methods in det.items():
        out[stem]={k:nme(methods['gt'],methods[k]) for k in ('input','official','photo','trained')}
    report={}
    for key,ids in [('new',[r['id'] for r in read(a.source/'new-face/records.json')]),('prior',[s for s in out if not s.startswith(('face-51','face-53','face-55'))])]:
        if not ids:continue
        common=[out[s] for s in ids if all(v is not None for v in out[s].values())]
        report[key]={'n':len(ids),'common':len(common),'mean':{k:float(np.mean([row[k] for row in common])) for k in ('input','official','photo','trained')},
                     'matched':{k:sum(out[s][k] is not None for s in ids) for k in ('input','official','photo','trained')}}
    (root/'face.json').write_text(json.dumps(dict(summary=report,rows=out),indent=1))
    for j in jobs:
        if j.wait()!=0:raise RuntimeError('OCR failed')
    print(report,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('weights','adapter','source','prior','old_ocr','dest'):ap.add_argument(k,type=Path)
    ap.add_argument('--paired',type=Path)
    ap.add_argument('--device',default='cpu')
    main(ap.parse_args())
