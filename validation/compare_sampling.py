"""Ordered sampling and mutable RandomState continuation against sklearn 1.6.1."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.utils.random import sample_without_replacement
from check_minibatch_sparse_memory import peak_memory

METHODS=['auto','tracking_selection','reservoir_sampling','pool']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,n,method,warm in itertools.product([0,7,42,2026,4294967295],[0,1,2,7,31,100,257],range(4),[0,1]):
        counts=sorted({0,min(1,n),min(2,n),n//100,n//5,99*n//100,max(0,n-1),n})
        for k in counts:yield dict(seed=seed,n=n,k=k,method=method,warm=warm)
    for seed,method,k in itertools.product([42,4294967295],range(4),[99,100,101,1999,2000,2001,9899,9900,9901]):
        yield dict(seed=seed,n=10000,k=k,method=method,warm=1)
    for seed,method,n in itertools.product([0,42,4294967295],[0,1],[2**30+1,2**31-1]):
        yield dict(seed=seed,n=n,k=32,method=method,warm=1)

def parse(output):
    result=[];lines=iter(output.splitlines())
    for line in lines:
        if not line.strip():continue
        name,count=line.split();values=next(lines,'').split();assert len(values)==int(count)
        result.append((name,np.array(values,dtype=float if name in ['prefix','continuation'] else np.int64)))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];max_normal=0.;sampled=0;memory=None
    for index,c in enumerate(fixtures()):
        seed,n,k,method,warm=[c[key] for key in ['seed','n','k','method','warm']];name=METHODS[method]
        expected=[('seeded',sample_without_replacement(n,k,method=name,random_state=seed))]
        rng=np.random.RandomState(seed);prefix=np.zeros(2)
        if warm:prefix[:]=[rng.random_sample(),rng.normal()]
        expected.append(('prefix',prefix))
        for _ in range(2):
            expected.append(('stateful',sample_without_replacement(n,k,method=name,random_state=rng)))
            expected.append(('continuation',np.array([rng.random_sample(),rng.normal()])))
            expected.append(('raw',rng.randint(0,2**32,size=3,dtype=np.uint32)))
        payload=f'{seed} {n} {k} {method+1} {warm}\n'
        run=subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        stdout,stderr=run.communicate(payload)
        assert run.returncode==0,(c,stdout[-200:],stderr[-3000:])
        if n==2**31-1 and seed==42 and method==0:
            peak=peak_memory(run);limit=256*1024**2
            assert 0<peak<limit,(c,peak)
            memory=dict(peak_bytes=peak,limit_bytes=limit,population=n,samples=k,
                        scope='per_process' if os.name=='nt' else 'children_high_water',passed=True)
        actual=parse(stdout);assert len(actual)==len(expected)
        for block,((field,got),(wanted_name,wanted)) in enumerate(zip(actual,expected)):
            assert field==wanted_name and got.shape==wanted.shape,(c,field,got.shape,wanted.shape)
            if field in ['prefix','continuation']:
                np.testing.assert_array_equal(got[:1],wanted[:1],err_msg=str((c,block,'uniform')))
                np.testing.assert_allclose(got[1:],wanted[1:],atol=5e-15,rtol=3e-14,err_msg=str((c,block,'normal')))
                max_normal=max(max_normal,float(np.max(abs(got[1:]-wanted[1:]),initial=0)))
            else:
                np.testing.assert_array_equal(got,wanted,err_msg=str((c,block,field)))
                if field!='raw':
                    assert len(np.unique(got))==k and all((got>=0)&(got<n))
                    sampled+=len(got)
            checks.append(dict(fixture=index,block=block,field=field,passed=True))
        configs.append(c)
        if (index+1)%200==0:print(index+1,'sampling fixtures passed',flush=True)
    assert memory is not None and sha(exe)==digest
    root=Path(sklearn.__file__).parent
    source_paths=['utils/random.py','utils/_random.pyx','utils/_random.pxd','utils/validation.py']
    import sklearn.utils._random as runtime
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        numpy=np.__version__,fixtures=len(configs),comparison_groups=len(checks),sampled_values=sampled,
        max_normal_absolute_error=max_normal,integer_uniform_and_raw_exact=True,large_population_memory=memory,
        configurations=configs,checks=checks,source_sha256={p:sha(root/p) for p in source_paths},
        source_binary_sha256=sha(runtime.__file__),executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'sampling groups passed; normal max error',max_normal,flush=True)

if __name__=='__main__':main()
