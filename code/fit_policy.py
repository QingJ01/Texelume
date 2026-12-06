"""Fit multi-action benefit from exported training pairs, choose a policy on validation only."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from selector import ACTIONS,predict_values,apply_scores

def read(p):return json.loads(p.read_text())
def arrays(rows):
    x=np.array([r['x'] for r in rows],dtype=np.float32)
    y=np.array([[r['actions'][a]['y'] for a in ACTIONS] for r in rows])
    lp=np.array([[r['actions'][a]['lp'] for a in ACTIONS] for r in rows])
    return x,y,lp

def portable(model):
    trees=[]
    for estimator in model.estimators_:
        t=estimator.tree_
        trees.append({'l':t.children_left.tolist(),'r':t.children_right.tolist(),'f':t.feature.tolist(),'t':t.threshold.tolist(),
                      'v':[row[:,0].tolist() if child==-1 else [] for row,child in zip(t.value,t.children_left)]})
    return trees

def validation(rows,ids,y,lp):
    ix=np.arange(len(rows));py=y[ix,ids];pl=lp[ix,ids]
    cells={}
    def cell(k,mask):
        if mask.any():
            cells[k]=dict(n=int(mask.sum()),processed=int((ids[mask]!=0).sum()),gain=float((py-y[:,0])[mask].mean()),
                          vs_photo_lp=float((pl-lp[:,2])[mask].mean()),vs_noise_lp=float((pl-lp[:,4])[mask].mean()),
                          vs_noise_y=float((py-y[:,4])[mask].mean()),gain_lp=float((lp[:,0]-pl)[mask].mean()))
    for dom in ('regular','animation','face','text','general'):
        domain=np.array([r['domain']==dom for r in rows])
        for tag in ('clear','degraded','noise','other'):
            cond=np.array([r['severity']=='clear' if tag=='clear' else r['severity']=='degraded' if tag=='degraded' else r['condition']=='noise' if tag=='noise' else r['severity']=='degraded' and r['condition']!='noise' for r in rows])
            cell(dom+'_'+tag,domain&cond)
    clean=min(cells[d+'_clear']['gain'] for d in ('regular','animation'))
    noise=np.mean([cells[d+'_noise']['vs_noise_lp'] for d in ('regular','animation')])
    score=np.mean([.3*(cells[d+'_clear']['gain']+60*cells[d+'_clear']['gain_lp'])+.7*(cells[d+'_degraded']['gain']+60*cells[d+'_degraded']['gain_lp']) for d in ('regular','animation','face','text','general')])
    score-=max(0,noise)*60
    photo_gap=max(cells[d+'_other']['vs_photo_lp'] for d in ('regular','animation'))
    return dict(guard=bool(clean>=-.05 and noise<=.012 and photo_gap<=.003),score=float(score),clean_floor=clean,noise_lp_gap=float(noise),other_photo_lp_gap=float(photo_gap),cells=cells)

def main(a):
    train=read(a.train);val=read(a.val)
    x,y,lp=arrays(train);vx,vy,vlp=arrays(val)
    annotated=np.array([r['domain'] in ('regular','animation') for r in train])
    condition=np.array([[r['condition']=='clear',r['condition']=='noise'] for r in train],dtype=float)
    condition_model=ExtraTreesRegressor(n_estimators=48,max_depth=11,min_samples_leaf=3,random_state=46138,n_jobs=2,max_features=.85)
    condition_model.fit(x[annotated],condition[annotated])
    probs=condition_model.predict(vx)
    rows=[];models={}
    for perceptual_weight in (45,85):
        targets=np.clip((y[:,1:]-y[:,:1]),-6,6)+perceptual_weight*np.clip(lp[:,:1]-lp[:,1:],-.16,.16)
        model=ExtraTreesRegressor(n_estimators=64,max_depth=10,min_samples_leaf=4,max_features=.86,n_jobs=2,random_state=49023)
        # Macro balance original-size scene datasets versus small prior specialist crops.
        domains=Counter(r['domain'] for r in train)
        weights=np.array([1/np.sqrt(domains[r['domain']]) for r in train])
        model.fit(x,targets,sample_weight=weights);models[perceptual_weight]=model
        scores=model.predict(vx)
        params=[(c,n,False,.72,.6,False) for c in (-.3,0,.2,.45,.7,1.) for n in (0,.12,.28)]
        params.extend((c,0,True,clean,noise,False) for c in (-.3,.2,.7) for clean in (.015,.03,.05,.12,.25,.4,.55,.72) for noise in (.25,.45,.6))
        # Prefer the original photo look on uncertain inputs. Clean and noise votes still depend only on the input.
        params.extend((0,0,True,clean,noise,True) for clean in (.015,.03,.05,.12,.25,.4,.55,.72) for noise in (.25,.45,.6))
        for c,n,protect,clean,noise,default in params:
            ids=np.array([ACTIONS.index(apply_scores(s,p,c,n,protect,clean,noise,default)) for s,p in zip(scores,probs)])
            for fine_table in (0,8,12,16):
                # An optional JPEG guard preserves finely quantized source texture.
                selected=np.where((vx[:,0]>0)&(vx[:,4].astype(np.float64)<=np.log1p(fine_table)),0,ids) if fine_table else ids
                result=validation(val,selected,vy,vlp)
                rows.append(dict(weight=perceptual_weight,copy_margin=c,noise_margin=n,protect=protect,clean_cut=clean,noise_cut=noise,photo_default=default,fine_table=fine_table,**result))
    best=max(rows,key=lambda r:(r['guard'],r['score']))
    policy={k:best[k] for k in ('weight','copy_margin','noise_margin','guard','protect','clean_cut','noise_cut','photo_default','fine_table')}
    policy.update(actions=ACTIONS,trees=portable(models[best['weight']]),train_n=len(train),val_n=len(val))
    policy["condition_model"]={"out_dim":2,"trees":portable(condition_model)}
    assert np.max(np.abs(np.stack([predict_values(policy["condition_model"],v) for v in vx])-probs))<1e-7
    reference=models[best['weight']].predict(vx)
    actual=np.stack([predict_values(policy,row) for row in vx])
    assert np.max(np.abs(actual-reference))<1e-7
    from selector import decide
    shipped=np.array([ACTIONS.index(decide(policy,row)) for row in vx])
    assert validation(val,shipped,vy,vlp)=={k:best[k] for k in ('guard','score','clean_floor','noise_lp_gap','other_photo_lp_gap','cells')}
    a.out.write_text(json.dumps(policy,separators=(',',':')))
    a.audit.write_text(json.dumps({'best':best,'search':[{k:v for k,v in r.items() if k!='cells'} for r in rows]},indent=1))
    print({k:v for k,v in best.items() if k!='cells'},len(train),len(val),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('train','val','out','audit'):p.add_argument(k,type=Path)
    main(p.parse_args())
