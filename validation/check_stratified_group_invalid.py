"""Source-matched StratifiedGroupKFold rejection checks."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

CASES={'one_split':'n_splits must be at least 2','too_many_samples':'n_splits exceeds sample count',
       'group_length':'group length mismatch','class_counts':'n_splits exceeds every class count',
       'empty':'n_splits exceeds sample count','negative_seed':'legacy RNG seed must be nonnegative'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,message in CASES.items():
        y=[0,0,1,1];groups=[0,1,2,3];k=5
        if name=='one_split':k=1
        elif name=='group_length':k=2;groups=[0,1,2]
        elif name=='class_counts':k=3;y=[0,0,1,1,2,2];groups=list(range(6))
        elif name=='empty':y=[];groups=[]
        elif name=='negative_seed':k=2
        try:
            model=StratifiedGroupKFold(k,shuffle=name=='negative_seed',random_state=-1 if name=='negative_seed' else None)
            list(model.split(np.zeros((len(y),1)),y,groups))
        except ValueError as error:source_error=str(error)
        else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'source-matched stratified group rejections passed',flush=True)

if __name__=='__main__':main()
