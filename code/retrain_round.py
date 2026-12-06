"""Rebuild the two text adapters, validation-selected routing and scene policy in an empty directory."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

def main(args):
    package=Path(__file__).resolve().parents[1]
    d=args.output.resolve()
    d.mkdir(parents=True,exist_ok=False)
    added=args.added.resolve();old=args.old.resolve()
    (d/'data').symlink_to(added,target_is_directory=True)
    (d/'run').mkdir();(d/'weights').mkdir()
    for name in ('Texelume.pth','Texelume-Denoise.pth','Texelume-Face.pth'):
        shutil.copy2(package/'weights'/name,d/'weights'/name)
    past=d/'previous'
    (past/'weights').mkdir(parents=True);(past/'source').symlink_to(old/'source',target_is_directory=True)
    shutil.copy2(package/'training/checkpoints/Texelume-Previous-Text.pth',past/'weights/Texelume-Previous-Text.pth')
    def run(script,*items):
        subprocess.run([sys.executable,str(package/'code'/(script+'.py')),*map(str,items)],check=True)
    train=['--data',old/'source/reader-data/train',added/'zh-train',added/'latin-train','--device',args.device]
    run('text_fit',d/'weights',old/'teachers/zh_sim_g2.pth',d/'run',*train)
    run('text_benchmark',d,past,'val','--device',args.device)
    run('mix_text',d)
    run('text_benchmark',d,past,'val','--tag','text-conservative-val','--models','light','mid','half','--device',args.device)
    run('teacher_text',d/'weights',past/'weights/Texelume-Previous-Text.pth',d/'run/text-240.pth',d/'run',*train)
    run('text_benchmark',d,past,'val','--tag','text-guard-val','--models','guard60','guard140','guard240','--device',args.device)
    run('text_select',d,past)
    run('fit_policy',package/'training/train-actions.json',package/'training/val-actions.json',d/'weights/Texelume-Selector.json',d/'run/selector-validation.json')
    print(d/'weights')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--added',required=True,type=Path,help='data directory in the new supplementary data archive')
    p.add_argument('--old',required=True,type=Path,help='data directory in the preceding multi-domain data and teachers archive')
    p.add_argument('--output',required=True,type=Path,help='new directory')
    p.add_argument('--device',default='mps',choices=['mps','cpu','cuda']);main(p.parse_args())
