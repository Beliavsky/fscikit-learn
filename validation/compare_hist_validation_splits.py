"""Exact sklearn holdout indices and continued uint32 RNG state."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import ShuffleSplit,StratifiedShuffleSplit

ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    groups=0;rejections=0;cases=0
    seeds=[0,1,17,42,2026,2147483648,4294967294,4294967295]
    for seed,kind,n,mode in itertools.product(seeds,[0,1],[1,6,23,99,101],range(7)):
        labels=np.array([-3,7,11])[np.arange(n)%3]
        if mode<3:fraction=[.1,.25,.8][mode];count=0;size=fraction
        elif mode<6:fraction=0;count=[1,max(1,n//3),n-1][mode-3];size=count
        else:fraction=0;count=0;size=None
        rng=np.random.RandomState(seed)
        splitter=(StratifiedShuffleSplit if kind else ShuffleSplit)(n_splits=3,test_size=size,random_state=rng)
        try:
            folds=list(splitter.split(np.zeros((n,1)),labels))
            expected_tail=rng.randint(0,2**32,size=17,dtype=np.uint64)
            valid=True
        except ValueError:valid=False
        payload=f'{kind} {n} {count} {fraction} {seed} 3\n'+' '.join(map(str,labels))+'\n'
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        if not valid:
            assert run.returncode!=0 and 'fscikit-learn:' in run.stdout+run.stderr,(seed,kind,n,mode,run)
            rejections+=1;continue
        assert run.returncode==0,(seed,kind,n,mode,run.stdout,run.stderr)
        lines=run.stdout.splitlines();assert len(lines)==7
        for index,(train,test) in enumerate(folds):
            for offset,want in enumerate([train,test]):
                actual=np.fromstring(lines[2*index+offset],sep=' ',dtype=int)-1
                np.testing.assert_array_equal(actual,want,err_msg=str((seed,kind,n,mode,index,offset)));groups+=1
        np.testing.assert_array_equal(np.fromstring(lines[-1],sep=' ',dtype=np.uint64),expected_tail);groups+=1;cases+=1
    report=dict(verification_complete=True,fixtures=cases,exact_comparison_groups=groups,rejections=rejections,
                native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{groups} exact validation-split/RNG groups / {cases} valid cases; {rejections} matched rejections')
if __name__=='__main__':main()
