"""Dense tensor/CSR safe_sparse_dot vs sklearn and explicit rounding certificates."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix,issparse
import sklearn
from sklearn.utils.extmath import safe_sparse_dot

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def shape(rank,n,left):
    return (n,) if rank==1 else (4,n) if left and rank==2 else (2,3,n) if left else (n,5) if rank==2 else (3,n,2)

def variants(a,b,c):
    for left,right in itertools.product([0,1] if a.ndim==2 else [0],[0,1] if b.ndim==2 else [0]):
        for dense in ([False,True] if left and right else [True]):
            yield dict(c,left=left,right=right,dense=dense),csr_matrix(a) if left else a,csr_matrix(b) if right else b

def fixtures():
    for seed,ra,rb,n in itertools.product([0,7,42],[1,2,3],[1,2,3],[0,1,7,31]):
        rng=np.random.RandomState(seed+91)
        a=rng.normal(size=shape(ra,n,True));b=rng.normal(size=shape(rb,n,False))
        a[abs(a)<.5]=0;b[abs(b)<.5]=0
        yield from variants(a,b,dict(seed=seed,kind='random'))
    for ra,rb,side in itertools.product([2,3],[2,3],['left','right']):
        ad=list(shape(ra,3,True));bd=list(shape(rb,3,False))
        if side=='left':ad[0]=0
        else:bd[-1]=0
        yield from variants(np.ones(ad),np.ones(bd),dict(kind='empty_outer',side=side))
    for seed,kind in itertools.product([0,7,42],['random','ieee','cancellation']):
        rng=np.random.RandomState(seed+13);n,k,p=4,7,5
        ac=rng.randint(k,size=12*n);bc=rng.randint(p,size=11*k)
        av=rng.normal(size=len(ac));bv=rng.normal(size=len(bc));av[::4]=0;bv[::5]=0
        if kind=='ieee':av[::7]=np.nan;av[1::9]=np.inf;bv[2::13]=-np.inf
        if kind=='cancellation':av=rng.choice([1.e16,-1.e16,1.,-1.],len(ac));bv[:]=1
        a=csr_matrix((av,ac,np.arange(0,len(ac)+1,12)),shape=(n,k))
        b=csr_matrix((bv,bc,np.arange(0,len(bc)+1,11)),shape=(k,p))
        for dense in [False,True]:yield dict(kind='raw_'+kind,seed=seed,left=1,right=1,dense=dense),a,b
        for left,right in [(a,b.toarray()),(a.toarray(),b),(a,rng.normal(size=k)),
                (rng.normal(size=k),b),(a,rng.normal(size=(2,k,3))),(rng.normal(size=(2,3,k)),b)]:
            yield dict(kind='raw_'+kind,seed=seed,left=int(issparse(left)),right=int(issparse(right)),dense=True),left,right
    for ra,rb in itertools.product([1,2,3],[1,2,3]):
        a=np.resize(np.array([1.e16,1.,-1.e16,.25,-1.]),shape(ra,33,True));b=np.ones(shape(rb,33,False))
        yield dict(kind='dense_cancellation',left=0,right=0,dense=True),a,b
    for kind in ['nan_inf','overflow']:
        a=np.array([[1.,0.,np.inf],[-1.,np.nan,2.]])
        b=np.array([[1.,0.],[0.,np.inf],[-np.inf,2.]])
        if kind=='overflow':a=np.array([[1.e308,1.e308,-1.e308],[1.e308,0.,1.e308]]);b=np.array([[1.,2.],[1.,2.],[1.,-2.]])
        yield from variants(a,b,dict(kind=kind))

def payload(c,a,b):
    dims=lambda x:list(x.shape)+[1]*(3-x.ndim)
    lines=[' '.join(map(str,[a.ndim,b.ndim,c['left'],c['right'],int(not c['dense'])])),
           ' '.join(map(str,dims(a))),' '.join(map(str,dims(b)))]
    for x in [a,b]:
        if issparse(x):lines += [str(x.nnz),' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),
            ' '.join(format(v,'.17g') for v in x.data)]
        else:lines.append(' '.join(format(v,'.17g') for v in x.ravel(order='F')))
    return '\n'.join(lines)+'\n'

def parse(output):
    lines=iter(output.splitlines());header=next(lines).split()
    if header[0]=='S':
        n,p,nnz=map(int,header[1:]);ptr=np.fromstring(next(lines),sep=' ',dtype=int)
        cols=np.fromstring(next(lines),sep=' ',dtype=int);data=np.fromstring(next(lines),sep=' ')
        assert len(cols)==len(data)==nnz
        return csr_matrix((data,cols,ptr),shape=(n,p))
    assert header[0]=='D';rank=int(header[1]);dims=tuple(map(int,header[2:]));assert len(dims)==rank
    return np.fromstring(next(lines),sep=' ').reshape(dims,order='F')

def cancellation_certificate(a,b,got,want):
    n=a.shape[-1];eps=np.finfo(float).eps;gamma=2*n*eps/(1-2*n*eps);max_native=max_source=max_bound=max_ratio=0.
    ash=a.shape[:-1];bsh=() if b.ndim==1 else b.shape[:-2]+b.shape[-1:]
    for at in np.ndindex(ash+bsh):
        av=a[at[:len(ash)]+(slice(None),)]
        bv=b if b.ndim==1 else b[at[len(ash):-1]+(slice(None),at[-1])]
        products=[Fraction.from_float(float(x))*Fraction.from_float(float(y)) for x,y in zip(av,bv)]
        exact=sum(products,Fraction());bound=gamma*float(sum(map(abs,products),Fraction()))
        ne=float(abs(Fraction.from_float(float(got[at]))-exact));se=float(abs(Fraction.from_float(float(want[at]))-exact))
        assert max(ne,se)<=bound,(at,ne,se,bound)
        max_bound=max(max_bound,bound);max_ratio=max(max_ratio,max(ne,se)/bound if bound else 0.)
        max_native=max(max_native,ne);max_source=max(max_source,se)
    return dict(native_error=max_native,source_error=max_source,gamma=gamma,max_bound=max_bound,max_error_bound_ratio=max_ratio,
                rule='2*n*eps/(1-2*n*eps) times exact sum absolute products',passed=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];certificates=[];source_warnings=[];rejections=[];values=0;max_error=regular_error=0.
    for index,(c,a,b) in enumerate(fixtures()):
        source_error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:wanted=safe_sparse_dot(a,b,dense_output=c['dense'])
            except ValueError as e:source_error=str(e)
        if caught:source_warnings.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        run=subprocess.run([str(exe)],input=payload(c,a,b),capture_output=True,text=True)
        if source_error:
            assert (c['left'] and b.ndim==3 and b.shape[-2]==0) or (c['right'] and a.ndim==3 and a.shape[-1]==0)
            assert run.returncode!=0 and 'sparse tensor zero contraction cannot be inferred' in run.stdout+run.stderr
            rejections.append(dict(fixture=index,source_error=source_error,passed=True))
            configs.append(dict(c,a_shape=a.shape,b_shape=b.shape))
            checks.append(dict(fixture=index,field='source_rejection',passed=True));continue
        assert run.returncode==0,(index,c,a.shape,b.shape,run.stdout,run.stderr)
        got=parse(run.stdout);assert issparse(got)==issparse(wanted) and got.shape==wanted.shape
        checks.append(dict(fixture=index,field='shape_and_storage',passed=True))
        fields=[('indptr',got.indptr,wanted.indptr),('indices',got.indices,wanted.indices),('data',got.data,wanted.data)] if issparse(got) else [('dense',got,np.asarray(wanted))]
        for name,actual,want in fields:
            if name in ['indices','indptr'] or c['left'] or c['right']:
                np.testing.assert_array_equal(actual,want,err_msg=str((index,c,name)))
            elif c['kind']=='dense_cancellation':
                certificates.append(dict(fixture=index,**cancellation_certificate(a,b,actual,want)))
            else:np.testing.assert_allclose(actual,want,atol=8.e-13,rtol=8.e-13,equal_nan=True,err_msg=str((index,c,name)))
            finite=np.isfinite(actual)&np.isfinite(want)
            if np.any(finite):
                error=float(np.max(abs(actual[finite]-want[finite])));max_error=max(max_error,error)
                if c['kind']!='dense_cancellation':regular_error=max(regular_error,error)
            values+=actual.size;checks.append(dict(fixture=index,field=name,passed=True))
        configs.append(dict(c,a_shape=a.shape,b_shape=b.shape))
        if (index+1)%100==0:print(index+1,'safe_sparse_dot fixtures passed',flush=True)
    assert sha(exe)==digest
    source=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_values=values,configurations=configs,checks=checks,
        dense_cancellation_certificates=certificates,source_rejections=rejections,source_warnings=source_warnings,max_absolute_difference=max_error,
        max_regular_absolute_difference=regular_error,
        sparse_paths_exact=True,executable_sha256=digest,validator_sha256=sha(__file__),
        source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')}),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'safe_sparse_dot groups passed',flush=True)

if __name__=='__main__':main()
