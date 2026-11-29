"""Exact nonnegative-integer set iteration vs running CPython set operations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def fixtures():
    for seed in range(24):
        rng=np.random.RandomState(seed+851)
        jobs=[]
        for a in range(1,9):
            count=int(rng.randint(0,300));values=rng.randint(0,67,size=count)*32+rng.randint(0,8,size=count)
            jobs.append((0,a,0,list(map(int,values))))
        for _ in range(300):
            op=int(rng.choice([0,1,2,3,4,5],p=[.1,.2,.1,.25,.25,.1]));a=int(rng.randint(1,9));b=int(rng.randint(1,9))
            if op in [0,4,5]:
                count=int(rng.randint(0,150)) if op==0 else 1
                values=list(map(int,rng.randint(0,200,size=count)*32+rng.randint(0,5,size=count)))
            else:values=[]
            jobs.append((op,a,b,values))
        yield jobs
    for n in [0,1,4,5,18,19,76,77,306,307,1228,1229,4914,4915,19660,19661,50001,78642,78643,80000]:
        for stride in [1,32]:
            values=[i*stride+1 for i in range(n)]
            yield [(0,1,0,values),(2,2,1,[]),(0,3,0,values[::9]),(3,2,3,[]),
                   (1,4,2,[]),(0,5,0,values[::2]),(3,1,5,[]),(1,4,1,[]),
                   (4,2,0,[2147483647]),(1,4,2,[]),(3,4,1,[])]


def main():
    assert sys.implementation.name=='cpython'
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    checks=0;values_checked=0;cases=0
    for jobs in fixtures():
        sets=[set() for _ in range(9)];expected=[];payload=f'8 {len(jobs)}\n'
        for op,a,b,values in jobs:
            payload+=f'{op} {a} {b} {len(values)}\n'
            if values:payload+=' '.join(map(str,values))+'\n'
            if op==0:sets[a]=set(values)
            elif op==1:sets[a].update(sets[b])
            elif op==2:
                if a!=b:sets[a]=sets[b].copy()
            elif op==3:sets[a]=sets[a]-sets[b]
            elif op==4:sets[a].add(values[0])
            else:expected.append([int(values[0] in sets[a])]);continue
            expected.append(list(sets[a]))
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        assert run.returncode==0,(cases,run.stdout[-1500:],run.stderr[-1500:])
        lines=run.stdout.splitlines();assert len(lines)==len(expected),(cases,len(lines),len(expected))
        for index,(line,want) in enumerate(zip(lines,expected)):
            got=np.fromstring(line,sep=' ',dtype=np.int64)
            np.testing.assert_array_equal(got,want,err_msg=f'fixture {cases}, job {index}, {jobs[index][:3]}')
            checks+=1;values_checked+=len(want)
        cases+=1
    report=dict(verification_complete=True,cpython=sys.version,numpy=np.__version__,fixtures=cases,
                exact_comparison_groups=checks,exact_integer_values=values_checked,
                native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256((ROOT/'src/sklearn_feature_sets.f90').read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} exact feature-set groups / {values_checked} integer values / {cases} fixtures passed')
if __name__=='__main__':main()
