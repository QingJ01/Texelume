import argparse,json,shutil,io
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from fit_policy import portable
from text_route import descriptor,latin_score

def read(p):return json.loads(p.read_text())
def run(a):
    root=a.root;past=a.past;X=[];y=[]
    for d in [past/'source/reader-data/train',root/'data/zh-train',root/'data/latin-train']:
        for r in read(d/'records.json'):
            key=r['id'];text=''.join(r['expected'])
            has_cjk=any('\u3400'<=ch<='\u9fff' for ch in text)
            if not has_cjk and not any(c.isascii() and c.isalnum() for c in text):continue
            with Image.open(d/(key+'.png')) as im:
                buf=io.BytesIO();im.convert('RGB').save(buf,'JPEG',quality=55,subsampling=2)
                with Image.open(buf) as f:X.append(descriptor(f))
            y.append(float(not has_cjk))
    y=np.array(y);model=ExtraTreesRegressor(n_estimators=32,max_depth=7,min_samples_leaf=4,max_features=.8,random_state=2401,n_jobs=2)
    model.fit(X,y,sample_weight=np.where(y>0,.5/y.mean(),.5/(1-y.mean())))
    policy={'trees':portable(model),'train_count':len(y)}
    rows={}
    for name in ('text-val','text-conservative-val','text-guard-val'):
        for r in read(root/'run'/name/'rows.json'):
            k=r['id']
            if k not in rows:
                with Image.open(root/'run'/name/r['group']/k/'input.jpg') as im:
                    r['latin_score']=latin_score(policy,im)
                rows[k]=r
            rows[k]['m'].update(r['m'])
    checks=[]
    # Fixed candidates and two script thresholds. The photo head is the fallback.
    configs=[(n,n,.5) for n in ('photo','120','240','360','light','mid','half','guard60','guard140','guard240')]
    configs.extend((low,hi,t) for low in ('photo','guard140') for hi in ('mid','guard140') if low!=hi for t in (.5,.75))
    for lo,hi,t in configs:
        cells={};moved=0
        for lang in ('zh','en'):
            subset=[r for r in rows.values() if r['lang']==lang];exact=ed=0
            for r in subset:
                act=hi if r['latin_score']>=t else lo;moved+=act!='photo'
                exact+=r['m'][act]['exact']-r['m']['photo']['exact']
                ed+=r['m'][act]['edits']-r['m']['photo']['edits']
            cells[lang]=dict(exact=exact,edits=ed)
        dx=sum(v['exact'] for v in cells.values());de=sum(v['edits'] for v in cells.values())
        viable=min(v['exact'] for v in cells.values())>=-1 and dx>=0 and de<=0
        checks.append(dict(lo=lo,hi=hi,threshold=t,passing=viable,score=dx-.35*de,cells=cells,active=int(moved)))
    chosen=max(checks,key=lambda v:(v['passing'],v['score'],v['lo']==v['hi']))
    best_trained=max([c for c in checks if c['hi']==c['lo'] and c['hi']!='photo'],key=lambda c:(c['passing'],c['score']))
    policy.update({k:chosen[k] for k in ('hi','lo','threshold')})
    (root/'weights/Texelume-Text-Policy.json').write_text(json.dumps(policy,separators=(',',':')))
    selected=sorted(set([chosen['hi'],chosen['lo'],best_trained['hi']])-{'photo'})
    for name in selected: shutil.copyfile(root/'run'/('text-'+name+'.pth'),root/'weights'/('Texelume-Text-'+name+'.pth'))
    shutil.copyfile(root/'run'/('text-'+best_trained['hi']+'.pth'),root/'weights/Texelume-Text-Fixed.pth')
    (root/'run/final-text-choice.json').write_text(json.dumps(dict(chosen=chosen,best_fixed=best_trained,selected=selected,table=checks),indent=1))
    print('chosen',chosen,'fixed',best_trained,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('past',type=Path);run(p.parse_args())
