"""Source-matched train_test_split validation and guarded IEEE rejection."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.model_selection import train_test_split

CASES={
 'empty':(0,{},'train_test_split requires at least two samples'),
 'one_sample':(1,{},'train_test_split requires at least two samples'),
 'test_zero':(10,dict(test_size=0),'integer split size must be positive'),
 'train_zero':(10,dict(train_size=0),'integer split size must be positive'),
 'test_negative':(10,dict(test_size=-1),'integer split size must be positive'),
 'test_count_large':(10,dict(test_size=10),'shuffle split count must be smaller than population'),
 'train_count_large':(10,dict(train_size=10),'shuffle split count must be smaller than population'),
 'test_fraction_one':(10,dict(test_size=1.),'split size fraction must lie between zero and one'),
 'train_fraction_negative':(10,dict(train_size=-1.),'split size fraction must lie between zero and one'),
 'test_nan':(10,dict(test_size=float('nan')),'split size fraction must be finite'),
 'train_inf':(10,dict(train_size=float('inf')),'split size fraction must be finite'),
 'fractions_sum':(10,dict(test_size=.6,train_size=.5),'shuffle split fractions sum exceeds one'),
 'counts_sum':(10,dict(test_size=6,train_size=5),'shuffle split sizes exceed population'),
 'mixed_sum':(10,dict(test_size=.6,train_size=5),'shuffle split sizes exceed population'),
 'empty_train':(10,dict(train_size=.01),'shuffle split training set is empty'),
 'strat_no_shuffle':(6,dict(shuffle=False,stratify=[0,0,0,1,1,1]),'stratification requires shuffling'),
 'strat_length':(6,dict(stratify=[0,0,0,1,1]),'stratify size mismatch'),
 'strat_singleton':(6,dict(stratify=[0,0,0,0,0,1]),'stratified shuffle classes require at least two samples'),
 'strat_test_small':(6,dict(test_size=1,stratify=[0,0,0,1,1,1]),'stratified shuffle sizes must cover every class'),
 'strat_train_small':(6,dict(train_size=1,stratify=[0,0,0,1,1,1]),'stratified shuffle sizes must cover every class'),
 'negative_seed':(10,dict(random_state=-1,shuffle=False),'train_test_split random_state must be nonnegative'),
 'logical_size':(10,dict(test_size=True),'split size must be an integer or real(dp)'),
 'int64_large':(10,dict(test_size=np.iinfo(np.int64).max),'split count exceeds native index range')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,(n,options,message) in CASES.items():
        try:train_test_split(np.arange(n),**options)
        except ValueError as error:source_error=str(error)
        else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'source-matched train_test_split rejections passed',flush=True)

if __name__=='__main__':main()
