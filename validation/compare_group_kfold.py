"""Exact GroupKFold shuffle and native NumPy-compatible count tie ordering."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,shuffle,ng,k,variant in itertools.product([0,7,42],[False,True],
            [2,3,5,8,16,17,31,64,129,257],[2,3,5,17],range(4)):
        if ng<k:continue
        rng=np.random.RandomState(seed+307)
        if variant==0:counts=np.full(ng,2)
        elif variant==1:counts=rng.randint(1,19,size=ng)
        elif variant==2:counts=np.ones(ng,int)
        else:counts=np.ones(ng,int);counts[0]=ng*3
        labels=np.arange(ng)*13-151
        groups=np.repeat(labels,counts);rng.shuffle(groups)
        yield dict(seed=seed,shuffle=shuffle,groups=ng,k=k,variant=variant),groups

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];indices=0;old_mismatches=0;sort_witnesses=0
    for index,(config,groups) in enumerate(fixtures()):
        seed=config['seed'];shuffle=config['shuffle'];k=config['k'];ng=config['groups']
        model=GroupKFold(k,shuffle=shuffle,random_state=seed if shuffle else None)
        expected=list(model.split(np.zeros((len(groups),1)),groups=groups))
        labels,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
        # Prove the exact integer-to-real count adapter against this installation.
        np.testing.assert_array_equal(np.argsort(counts),np.argsort(counts.astype(float)))
        sort_witnesses+=1
        if not shuffle:
            order=np.lexsort((-np.arange(ng),-counts));loads=np.zeros(k,int);assignment=np.zeros(ng,int)
            for g in order:
                f=np.argmin(loads);assignment[g]=f;loads[f]+=counts[g]
            old_mismatches+=any(not np.array_equal(np.flatnonzero(assignment[inverse]==f),test) for f,(_,test) in enumerate(expected))
        payload=f'{len(groups)} {k} {int(shuffle)} {seed}\n'+' '.join(map(str,groups))+'\n'
        run=subprocess.run([str(exe)],input=payload,capture_output=True,text=True)
        assert run.returncode==0,(config,run.stdout[-200:],run.stderr[-3000:])
        lines=iter(run.stdout.splitlines());assert int(next(lines))==model.get_n_splits()
        visits=np.zeros(len(groups),int)
        for f,(train,test) in enumerate(expected):
            nt,nq=map(int,next(lines).split());native_train=np.array(next(lines).split(),int)-1;native_test=np.array(next(lines).split(),int)-1
            assert len(native_train)==nt and len(native_test)==nq
            np.testing.assert_array_equal(native_train,train,err_msg=str((config,f,'train')))
            np.testing.assert_array_equal(native_test,test,err_msg=str((config,f,'test')))
            assert not np.intersect1d(groups[native_train],groups[native_test]).size
            if shuffle:assert len(np.unique(groups[native_test]))==ng//k+(f<ng%k)
            visits[native_test]+=1;indices+=nt+nq
            checks.extend([dict(fixture=index,fold=f,field=field,passed=True) for field in ['train','test','group_partition']])
        assert all(visits==1) and not list(lines)
        checks.append(dict(fixture=index,field='coverage_count_adapter_and_replay',passed=True));configs.append(config)
        if (index+1)%100==0:print(index+1,'GroupKFold fixtures passed',flush=True)
    assert old_mismatches>0,'corpus must expose the old tie-order defect'
    root=Path(sklearn.__file__).parent;assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,numpy=np.__version__,
        fixtures=len(configs),comparison_groups=len(checks),compared_indices=indices,configurations=configs,checks=checks,
        old_tie_order_mismatches=int(old_mismatches),integer_real_argsort_witnesses=sort_witnesses,
        source_sha256={'model_selection/_split.py':sha(root/'model_selection/_split.py')},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'GroupKFold groups passed exactly',flush=True)

if __name__=='__main__':main()
