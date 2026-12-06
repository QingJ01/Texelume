import argparse,io,json,shutil,subprocess,tempfile
from pathlib import Path
from collections import defaultdict
import torch
from PIL import Image
from eval_pairs import Compare
from ocr_score import normalize,edit_distance
from specialists import save_jpeg

def read(p):return json.loads(p.read_text())
def cases(root,past,phase):
    if phase=='val':
        groups=[('oldcal',past/'source/reader-data/val'),('newcal',root/'data/text-val')]
    else:
        groups=[('new-zh',root/'data/zh-test'),('new-en',root/'data/latin-test')]
        for label in ('old-zh','old-latin','new-zh','new-latin','confirm-zh','confirm-latin'):
            groups.append(('legacy-'+label,past/'run/reading'/label))
    for name,d in groups:
        for r in read(d/'records.json'):
            key=r['id'];lang=r.get('lang') or ('zh' if 'zh' in name or key.startswith('zhval') else 'en')
            if name.startswith('legacy'):path=d/'input'/(key+'.jpg')
            else:path=d/(key+'.png')
            yield name,key,lang,path,normalize(''.join(r['expected']))

def run(a):
    torch.set_num_threads(2)
    root=a.root;past=a.past;dest=root/'run'/(a.tag or 'text-'+a.phase);dest.mkdir(exist_ok=True)
    snapshots=['120','240','360'] if a.phase=='val' else [str(read(root/'run/text-choice.json')['step'])]
    if a.models:snapshots=a.models
    models=Compare(root/'weights',{**{s:root/'run'/('text-'+s+'.pth') for s in snapshots},'previous':past/'weights/Texelume-Previous-Text.pth'},a.device,include_official=False)
    rows=[];records=[];paths=[];path_index={}
    with tempfile.TemporaryDirectory(prefix='ocr-round2-') as tmp:
        for group,key,lang,ref,expect in cases(root,past,a.phase):
            d=dest/group/key;d.mkdir(parents=True,exist_ok=True)
            src=d/'input.jpg'
            if ref.suffix=='.jpg':shutil.copyfile(ref,src)
            else:save_jpeg(ref,src)
            index=len(rows);row=dict(id=key,group=group,lang=lang,expected=expect,m={});rows.append(row)
            files={'input':src}
            for method,b,_ in models.encoded(src):
                f=d/(method+'.webp');f.write_bytes(b);files[method]=f
            for method,f in files.items():
                fn=Path(tmp)/(str(index)+'-'+method+'.png')
                with Image.open(f) as im:im.resize((im.width*3,im.height*3),Image.Resampling.BICUBIC).save(fn)
                paths.append(str(fn));path_index[str(fn)]=(index,method)
        for i in range(0,len(paths),160):
            results=json.loads(subprocess.check_output(['swift',str(Path(__file__).with_name('ocr.swift')),*paths[i:i+160]]))
            for r in results:
                idx,method=path_index[r['path']];actual=normalize(''.join(r['lines']));exp=rows[idx]['expected']
                rows[idx]['m'][method]=dict(actual=actual,exact=int(actual==exp),edits=edit_distance(exp,actual))
    (dest/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    summary={}
    groupings=['zh','en'] if a.phase=='val' else ['new-zh','new-en','legacy-zh','legacy-en']
    for g in groupings:
        if a.phase=='val':sub=[r for r in rows if r['lang']==g]
        elif g.startswith('legacy'):sub=[r for r in rows if r['group'].startswith('legacy') and r['lang']==g.split('-')[1]]
        else:sub=[r for r in rows if r['group']==g]
        summary[g]={m:{'n':len(sub),'exact':sum(r['m'][m]['exact'] for r in sub),'edits':sum(r['m'][m]['edits'] for r in sub)} for m in rows[0]['m']}
    print(summary,flush=True);(dest/'summary.json').write_text(json.dumps(summary,indent=1))
    if a.phase=='val' and not a.tag:
        table=[]
        for s in snapshots:
            exact=[v[s]['exact']-v['photo']['exact'] for v in summary.values()]
            errors=[v[s]['edits']-v['photo']['edits'] for v in summary.values()]
            score=sum(exact)-.35*sum(errors)
            table.append(dict(step=int(s),pass_gate=min(exact)>=-1 and sum(exact)>=0 and sum(errors)<=0,score=score,delta_correct=exact,delta_edits=errors))
        choice=max(table,key=lambda r:(r['pass_gate'],r['score'],-r['step']))
        (root/'run/text-choice.json').write_text(json.dumps(dict(**choice,candidates=table),indent=1))
        shutil.copyfile(root/'run'/f"text-{choice['step']}.pth",root/'weights/Texelume-Text-Fixed.pth')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('past',type=Path);p.add_argument('phase',choices=['val','test']);p.add_argument('--device',default='mps');p.add_argument('--models',nargs='+');p.add_argument('--tag');run(p.parse_args())
