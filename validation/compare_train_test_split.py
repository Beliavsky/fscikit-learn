"""Exact index adapter for sklearn train_test_split, including discarded rows."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    sizes=[(None,None),(.25,None),(None,.6),(.2,.5),(2,None),(None,3),(2,3),(.2,3),(2,.5)]
    for seed,n,shuffle,variant,(te,tr) in itertools.product([0,7,42,2026,314159],[5,11,20,37,100],
            [False,True],range(4),sizes):
        if variant and not shuffle:continue
        y=None
        if variant:
            if variant==1:y=np.arange(n)%2
            elif variant==2:y=np.arange(n)%3
            else:y=np.zeros(n,int);y[-2:]=1
            y=np.array([91,-31,7])[y]
        try:
            # Validation rejects several small population/stratification pairs.
            train_test_split(np.arange(n),test_size=te,train_size=tr,shuffle=shuffle,random_state=seed,stratify=y)
        except ValueError:continue
        yield dict(seed=seed,n=n,shuffle=shuffle,variant=variant,test_size=te,train_size=tr),y
    for seed in [0,42]:
        for te in [np.nextafter(.2,0),np.nextafter(.2,1),np.nextafter(.7,0),np.nextafter(.7,1)]:
            yield dict(seed=seed,n=10,shuffle=True,variant=0,test_size=float(te),train_size=None),None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];indices=0;discarded=0;missing_class=0
    for index,(config,y) in enumerate(fixtures()):
        n=config['n'];te=config['test_size'];tr=config['train_size']
        want_train,want_test=train_test_split(np.arange(n),test_size=te,train_size=tr,shuffle=config['shuffle'],
                                             random_state=config['seed'],stratify=y)
        kind=lambda v:0 if v is None else 2 if isinstance(v,int) else 1
        payload=' '.join(map(str,[n,config['seed'],int(config['shuffle']),int(y is not None),kind(te),kind(tr),te or 0,tr or 0]))+'\n'
        if y is not None:payload+=' '.join(map(str,y))+'\n'
        run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
        assert run.returncode==0,(config,run.stdout[-200:],run.stderr[-3000:])
        lines=iter(run.stdout.splitlines());nt,nq=map(int,next(lines).split())
        train=np.array(next(lines).split(),int)-1;test=np.array(next(lines).split(),int)-1
        assert len(train)==nt and len(test)==nq
        np.testing.assert_array_equal(train,want_train,err_msg=str((config,'train')))
        np.testing.assert_array_equal(test,want_test,err_msg=str((config,'test')))
        if y is not None:
            np.testing.assert_array_equal(np.array(next(lines).split(),int),y)
            missing_class+=len(np.unique(y[test]))<len(np.unique(y))
        assert not list(lines) and not np.intersect1d(train,test).size
        assert all((train>=0)&(train<n)) and all((test>=0)&(test<n))
        discarded+=n-nt-nq;indices+=nt+nq
        checks.extend(dict(fixture=index,field=field,passed=True) for field in ['train','test','partition_input_and_replay'])
        configs.append(config)
        if (index+1)%200==0:print(index+1,'train_test_split fixtures passed',flush=True)
    assert discarded>0 and missing_class>0
    root=Path(sklearn.__file__).parent;assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        fixtures=len(configs),comparison_groups=len(checks),compared_indices=indices,discarded_rows=discarded,
        test_folds_missing_class=int(missing_class),configurations=configs,checks=checks,
        source_sha256={'model_selection/_split.py':sha(root/'model_selection/_split.py')},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'train_test_split groups passed exactly',flush=True)

if __name__=='__main__':main()
