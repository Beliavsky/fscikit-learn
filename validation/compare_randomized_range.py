"""Public randomized_range_finder, CSR products and RNG continuation vs sklearn."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.utils.extmath import randomized_range_finder

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    settings=[(0,'auto'),(2,'auto'),(3,'auto'),(1,'QR'),(3,'LU'),(2,'none'),(-2,'mystery'),(1,'LUx')]
    for seed,(n,p),(power,norm),k,storage in itertools.product(
            [0,42,4294967295],[(19,7),(7,19),(13,13),(1,5)],settings,[0,1,4],[0,1]):
        rng=np.random.RandomState(191+n+p);a=rng.normal(size=(n,p));a[abs(a)<.7]=0
        mode=2 if (power+k+storage)%3==0 else 1 if seed>2**31-1 else 0
        yield dict(seed=seed,n=n,p=p,k=k,power=power,norm=norm,storage=storage,mode=mode,
                   warm=int(mode==2 and k%2==1),kind='random'),a
    for (n,p),k,power,norm,storage in itertools.product(
            [(0,5),(5,0),(0,0),(5,1)], [0,1,8], [0,3], ['auto','QR','LU'],[0,1]):
        yield dict(seed=42,n=n,p=p,k=k,power=power,norm=norm,storage=storage,mode=2,warm=1,kind='empty_or_thin'),np.zeros((n,p))
    for kind,k,power,norm,storage in itertools.product(['rank2','zero'],[2,5,20],[0,2,4],['none','QR','LU'],[0,1]):
        rng=np.random.RandomState(73);a=rng.normal(size=(11,2))@rng.normal(size=(2,8))
        if kind=='zero':a[:]=0
        yield dict(seed=7,n=11,p=8,k=k,power=power,norm=norm,storage=storage,mode=2,warm=1,kind=kind),a
    for norm,power,k in itertools.product(['auto','LU','QR','none'],[0,3],[1,4,11]):
        # Deliberately unsorted columns, duplicate entries and stored zeros.
        ptr=np.arange(0,7*5+1,5);cols=np.tile([4,1,4,0,3],7)
        data=np.random.RandomState(91).normal(size=len(cols));data[::5]=0
        a=csr_matrix((data,cols,ptr),shape=(7,6))
        yield dict(seed=4294967295,n=7,p=6,k=k,power=power,norm=norm,storage=2,mode=2,warm=1,kind='raw_csr'),a
    for storage in [0,1]:
        yield dict(seed=0,n=7,p=3,k=2,power=1,norm='auto',storage=storage,mode=3,warm=0,kind='default_seed'),np.arange(21.).reshape(7,3)

def payload(c,a):
    lines=[' '.join(str(c[k]) for k in ['n','p','k','power','storage','mode','warm','seed']),c['norm']]
    if c['storage']==2:
        lines += [str(a.nnz),' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),
                  ' '.join(format(v,'.17g') for v in a.data)]
    else:lines += [' '.join(format(v,'.17g') for v in row) for row in a]
    return '\n'.join(lines)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];certificates=[];source_warnings=[]
    errors={k:0. for k in ['basis','projector','orthogonality','normal','capture']};values=0
    def passed(index,field):checks.append(dict(fixture=index,field=field,passed=True))
    for index,(c,a) in enumerate(fixtures()):
        source_a=a if c['storage'] in [0,2] else csr_matrix(a)
        rng=np.random.RandomState(c['seed'])
        if c['mode']==2:rng.normal(size=c['warm'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            want=randomized_range_finder(source_a,size=c['k'],n_iter=c['power'],
                 power_iteration_normalizer=c['norm'],random_state=rng if c['mode']==2 else c['seed'])
        if caught:source_warnings.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload(c,a),text=True,capture_output=True)
        assert run.returncode==0,(index,c,run.stdout,run.stderr)
        lines=iter(run.stdout.splitlines());n,k=map(int,next(lines).split());got=np.array(
            [list(map(float,next(lines).split())) for _ in range(n)]).reshape(n,k)
        assert got.shape==want.shape,(index,c,got.shape,want.shape);passed(index,'shape')
        values+=got.size
        orth=float(np.max(abs(got.T@got-np.eye(k)),initial=0.));assert orth<3.e-12,(c,'orthogonality',orth)
        errors['orthogonality']=max(errors['orthogonality'],orth);passed(index,'orthogonality')
        dense=a.toarray() if c['storage']==2 else a
        rank=np.linalg.matrix_rank(dense) if dense.size else 0
        if k>=rank and rank<min(dense.shape,default=0) or k>rank:
            scale=max(1.,np.linalg.norm(dense));native_error=np.linalg.norm(dense-got@(got.T@dense))/scale
            source_error=np.linalg.norm(dense-want@(want.T@dense))/scale
            assert max(native_error,source_error)<2.e-10,(c,'range capture',native_error,source_error)
            certificates.append(dict(fixture=index,rank=int(rank),width=k,native_capture=float(native_error),
                source_capture=float(source_error),bound=2.e-10,reason='nonunique null completion',passed=True))
            errors['capture']=max(errors['capture'],float(native_error));passed(index,'source_range_certificate')
        else:
            np.testing.assert_allclose(got,want,atol=2.e-9,rtol=2.e-9,err_msg=str((index,c,'basis')))
            errors['basis']=max(errors['basis'],float(np.max(abs(got-want),initial=0.)));passed(index,'basis')
            project=float(np.max(abs(got@got.T-want@want.T),initial=0.));assert project<3.e-9,(c,'projector',project)
            errors['projector']=max(errors['projector'],project);passed(index,'projector')
        if c['mode']==2:
            for field,wanted in [('normal',rng.normal(size=4)),('uniform',rng.uniform(size=4)),
                                  ('raw',rng.randint(0,2**32,size=4,dtype=np.uint32))]:
                actual=np.array(list(map(int if field=='raw' else float,next(lines).split())))
                np.testing.assert_array_equal(actual,wanted,err_msg=str((index,c,field)));passed(index,field)
        assert next(lines,None) is None
        configs.append(c)
        if (index+1)%100==0:print(index+1,'randomized_range fixtures passed',flush=True)
    assert sha(exe)==digest
    source=Path(sklearn.__file__).parent
    result=dict(verification_complete=True,profile=args.profile,fixtures=len(configs),comparison_groups=len(checks),
        compared_basis_values=values,configurations=configs,checks=checks,nonunique_basis_certificates=certificates,
        max_errors=errors,rng_continuations_exact=True,source_warnings=source_warnings,
        executable_sha256=digest,validator_sha256=sha(__file__),sklearn=sklearn.__version__,numpy=np.__version__,
        scipy=scipy.__version__,source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')})
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'randomized_range groups passed',flush=True)

if __name__=='__main__':main()
