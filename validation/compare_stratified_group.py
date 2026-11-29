"""Exact StratifiedGroupKFold ordered indices and source warnings."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,shuffle,k,ng,c,variant in itertools.product([0,7,42],[False,True],[2,3,5,9],[1,4,13,32],[1,2,3,8],range(3)):
        rng=np.random.RandomState(seed+937);n=max(k*c*2,ng*3+7)
        group=rng.randint(ng,size=n)
        if variant==0:y=rng.randint(c,size=n)
        elif variant==1:y=group%c
        else:y=np.arange(n)%c
        if max(np.unique(y,return_counts=True)[1])<k:continue
        yield dict(seed=seed,shuffle=shuffle,k=k,groups=ng,classes=c,variant=variant),y*7-11,group*13-37
    # Warning, empty-fold, severe imbalance and repeated-equal-distribution cases.
    for k,shuffle in itertools.product([2,5,9,17],[False,True]):
        y=np.zeros(180,int);y[0]=1;y[1:4]=2;groups=np.arange(180)%23
        yield dict(seed=2026,shuffle=shuffle,k=k,special='rare_classes'),y,groups
        y=np.tile(np.arange(9),40);groups=np.repeat(np.arange(40),9)
        yield dict(seed=314159,shuffle=shuffle,k=k,special='equal_distributions'),y,groups

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];warnings_found=[];indices=0;empty=0
    for index,(config,y,groups) in enumerate(fixtures()):
        seed=config['seed'];shuffle=config['shuffle'];k=config['k']
        model=StratifiedGroupKFold(k,shuffle=shuffle,random_state=seed if shuffle else None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');expected=list(model.split(np.zeros((len(y),1)),y,groups))
        payload=f'{len(y)} {k} {int(shuffle)} {seed}\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,groups))+'\n'
        run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
        assert run.returncode==0,(config,run.stdout[-200:],run.stderr[-3000:])
        lines=iter(run.stdout.splitlines());count,warning=map(int,next(lines).split())
        assert count==model.get_n_splits() and warning==bool(caught),(config,count,warning,caught)
        if caught:warnings_found.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        visits=np.zeros(len(y),int)
        for fold,(train,test) in enumerate(expected):
            ntrain,ntest=map(int,next(lines).split())
            native_train=np.array(next(lines).split(),int)-1;native_test=np.array(next(lines).split(),int)-1
            assert len(native_train)==ntrain and len(native_test)==ntest
            np.testing.assert_array_equal(native_train,train,err_msg=str((config,fold,'train')))
            np.testing.assert_array_equal(native_test,test,err_msg=str((config,fold,'test')))
            assert not np.intersect1d(groups[native_train],groups[native_test]).size
            visits[native_test]+=1;indices+=ntrain+ntest;empty+=ntest==0
            checks.extend([dict(fixture=index,fold=fold,field=field,passed=True) for field in ['train','test','group_disjoint']])
        assert all(visits==1);assert not list(lines)
        checks.append(dict(fixture=index,field='test_partition_and_warning',passed=True));configs.append(config)
        if (index+1)%100==0:print(index+1,'stratified group fixtures passed',flush=True)
    root=Path(sklearn.__file__).parent
    assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        fixtures=len(configs),comparison_groups=len(checks),compared_indices=indices,empty_test_folds=int(empty),
        configurations=configs,checks=checks,source_warnings=warnings_found,executable_sha256=digest,
        source_sha256={'model_selection/_split.py':sha(root/'model_selection/_split.py')},validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'stratified group groups passed exactly',flush=True)

if __name__=='__main__':main()
