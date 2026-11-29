"""Source-matched single-fold splitter rejection checks."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import KFold,StratifiedKFold

CASES={**{f'plain_{c}':'invalid KFold n_splits' for c in ['one','large','empty']},
       **{f'strat_{c}':'invalid stratified n_splits' for c in ['one','large','empty']},
       'strat_classes':'stratified n_splits exceeds every class count',
       **{f'{kind}_seed':'legacy RNG seed must be nonnegative' for kind in ['plain','strat']}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,message in CASES.items():
        kind,variant=name.split('_');y=[0,0,0,1,1,1];k=5
        if variant=='one':k=1
        elif variant=='large':k=7
        elif variant=='empty':y=[]
        elif variant=='classes':k=3;y=[0,0,1,1,2,2]
        elif variant=='seed':k=3
        try:
            model=(KFold if kind=='plain' else StratifiedKFold)(k,shuffle=variant=='seed',random_state=-1 if variant=='seed' else None)
            list(model.split(np.zeros((len(y),1)),y))
        except ValueError as error:source_error=str(error)
        else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'source-matched KFold/StratifiedKFold rejections passed',flush=True)

if __name__=='__main__':main()
