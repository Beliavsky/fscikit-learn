"""Source-matched GroupKFold rejection checks."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import GroupKFold

CASES={'empty':'GroupKFold groups must be nonempty',
       **{k:'GroupKFold requires 2 <= n_splits <= number of groups' for k in ['one_split','few_samples','few_groups']},
       'negative_seed':'legacy RNG seed must be nonnegative'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,message in CASES.items():
        groups={'empty':[],'one_split':[0,1,2,3],'few_samples':[0],'few_groups':[0,0,0,0],
                'negative_seed':[0,1,2,3]}[name];k=1 if name=='one_split' else 5 if name=='empty' else 2
        try:
            model=GroupKFold(k,shuffle=name=='negative_seed',random_state=-1 if name=='negative_seed' else None)
            list(model.split(np.zeros((len(groups),1)),groups=groups))
        except ValueError as error:source_error=str(error)
        else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'source-matched GroupKFold rejections passed',flush=True)

if __name__=='__main__':main()
