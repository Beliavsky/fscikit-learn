"""Exact single KFold and StratifiedKFold indices, warnings and label invariance."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.model_selection import KFold,StratifiedKFold

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,shuffle,n,k in itertools.product([0,7,42,2026,314159],[False,True],[2,3,7,16,31,64,129],[2,3,5,9]):
        if k>n:continue
        yield dict(kind=0,seed=seed,shuffle=shuffle,k=k,variant='plain'),np.zeros(n,int)
        rng=np.random.RandomState(seed+137)
        for c in [1,2,3,7]:
            for variant in ['blocks','mixed','rare']:
                y=np.arange(n)%c
                if variant=='blocks':y=np.sort(y)
                elif variant=='mixed':rng.shuffle(y)
                elif c>1:y[:]=0;y[-min(c-1,n-1):]=np.arange(1,min(c,n))
                # Nonmonotonic names, first observed class generally not smallest.
                labels=np.array([91,-31,7,-2,103,-90,0]);y=labels[y]
                if np.max(np.unique(y,return_counts=True)[1])<k:continue
                yield dict(kind=1,seed=seed,shuffle=shuffle,k=k,variant=variant,classes=c),y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];indices=0;warning_cases=[];class_order_witnesses=0
    for index,(config,y) in enumerate(fixtures()):
        kind=config['kind'];shuffle=config['shuffle'];k=config['k'];seed=config['seed']
        cls=[KFold,StratifiedKFold][kind];model=cls(k,shuffle=shuffle,random_state=seed if shuffle else None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');expected=list(model.split(np.zeros((len(y),1)),y))
        if kind and not shuffle and np.min(np.unique(y,return_counts=True)[1])>=k:
            # Reconstruct old sorted-label allocation to prove this corpus exposes it.
            assignment=np.zeros(len(y),int);offset=0
            for label in np.unique(y):
                members=np.flatnonzero(y==label);allocation=np.bincount((np.arange(len(members))+offset)%k,minlength=k)
                assignment[members]=np.repeat(np.arange(k),allocation);offset+=len(members)
            class_order_witnesses+=any(not np.array_equal(np.flatnonzero(assignment==f),test) for f,(_,test) in enumerate(expected))
        payload=f'{kind} {len(y)} {k} {int(shuffle)} {seed}\n'+' '.join(map(str,y))+'\n'
        run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
        assert run.returncode==0,(config,run.stdout[-200:],run.stderr[-3000:])
        lines=iter(run.stdout.splitlines());count,warning=map(int,next(lines).split())
        assert count==model.get_n_splits() and warning==bool(caught),(config,count,warning,caught)
        if caught:warning_cases.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        visits=np.zeros(len(y),int)
        for f,(train,test) in enumerate(expected):
            nt,nq=map(int,next(lines).split());native_train=np.array(next(lines).split(),int)-1;native_test=np.array(next(lines).split(),int)-1
            assert len(native_train)==nt and len(native_test)==nq
            np.testing.assert_array_equal(native_train,train,err_msg=str((config,f,'train')))
            np.testing.assert_array_equal(native_test,test,err_msg=str((config,f,'test')))
            assert np.array_equal(np.union1d(native_train,native_test),np.arange(len(y)))
            visits[native_test]+=1;indices+=nt+nq
            checks.extend([dict(fixture=index,fold=f,field=field,passed=True) for field in ['train','test','partition']])
        assert all(visits==1) and not list(lines)
        checks.append(dict(fixture=index,field='count_warning_replay',passed=True));configs.append(config)
        if (index+1)%250==0:print(index+1,'single-fold splitter fixtures passed',flush=True)
    assert class_order_witnesses>0
    root=Path(sklearn.__file__).parent;assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        fixtures=len(configs),comparison_groups=len(checks),compared_indices=indices,configurations=configs,checks=checks,
        old_class_order_witnesses=int(class_order_witnesses),warning_fixtures=warning_cases,
        source_sha256={'model_selection/_split.py':sha(root/'model_selection/_split.py')},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'single-fold splitter groups passed exactly',flush=True)

if __name__=='__main__':main()
