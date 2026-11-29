"""In-place SVD orientation and typed/stored density against sklearn 1.6.1."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from scipy.sparse import csr_matrix
import sklearn
from sklearn.utils.extmath import svd_flip,density

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16,np.complex128,np.complex64]

def encoded(a):
    if a is None or not a.size:return '\n'
    flat=a.ravel(order='F')
    if a.dtype.kind=='b':words=['.true.' if v else '.false.' for v in flat]
    elif a.dtype.kind in 'iu':words=[str(int(v)) for v in flat]
    elif a.dtype.kind=='c':words=[f'({float(v.real):.17g},{float(v.imag):.17g})' for v in flat]
    else:words=[format(float(v),'.17g') for v in flat]
    return ' '.join(words)+'\n'

def sign_fixtures():
    rng=np.random.RandomState(129)
    for n,k,m,based,variant in itertools.product([0,1,3,17],[0,1,2,5],[0,1,7],[True,False],range(4)):
        if (based and n==0) or (not based and m==0):continue
        u=rng.normal(size=(n,k));v=rng.normal(size=(k,m));decision=u if based else v.T
        if variant==1:decision[:]=0
        if variant==2 and decision.shape[0]:
            decision[0,:]=-3
            if decision.shape[0]>1:decision[-1,:]=3
        if variant==3 and k:
            for j in range(k):
                decision[:,j]=0
                decision[0,j]=[np.nan,np.inf,-np.inf][j%3]
                decision[-1,j]=[np.inf,-np.inf,np.nan][j%3]
            other=v if based else u
            if other.size:other.flat[0]=np.inf
        yield 'both',u,v,based
    for n,k in itertools.product([1,3,129],[0,1,4]):
        yield 'u_only',rng.normal(size=(n,k)),None,True
        yield 'v_only',None,rng.normal(size=(k,n)),False
    for n,other,m in itertools.product([0,1,4],[0,1,3,7],[0,1,5]):
        if n:yield 'broadcast',-np.ones((n,1)),rng.normal(size=(other,m)),True
        if m:yield 'broadcast',rng.normal(size=(n,other)),-np.ones((1,m)),False
    for based in [True,False]:
        for values in [[-0.,0.],[-2.,2.],[np.nan,1.],[np.inf,-np.inf],[0.,0.]]:
            if based:yield 'special',np.array(values).reshape(2,1),np.array([[-3.,4.]]),True
            else:yield 'special',np.array([[-3.],[4.]]),np.array(values).reshape(1,2),False
    for based in [True,False]:
        zero=np.array([[0.,-0.],[-0.,0.]])
        exceptional=np.array([[np.inf,-np.inf],[np.nan,1.]])
        yield 'zero_times_inf',zero if based else exceptional,exceptional if based else zero,based
    for shape in [(1,1),(3,7),(7,3),(20,4),(4,20),(12,12)]:
        u,_,v=np.linalg.svd(rng.normal(size=shape),full_matrices=False)
        for based in [True,False]:yield 'from_svd',u.copy(),v.copy(),based

def dense_fixtures():
    rng=np.random.RandomState(177)
    shapes=[(),(1,),(2,),(7,),(129,),(1,1),(3,7),(129,2),(2,3,4),(1,1,7)]
    for dtype,shape,variant in itertools.product(DTYPES,shapes,range(3)):
        count=int(np.prod(shape)) if shape else 1
        if dtype in [np.complex64,np.complex128]:
            x=np.empty(count,dtype=dtype);x.real=rng.normal(size=count);x.imag=rng.normal(size=count)
            x[::3]=0
            if variant==1:x.real[::2]=np.nan;x.imag[1::2]=np.inf
            if variant==2:x.real[::2]=-0.;x.imag[::2]=-0.
        elif dtype in [np.float64,np.float32]:
            x=rng.normal(size=count).astype(dtype);x[::3]=0
            if variant==1:x[::2]=np.nan;x[1::4]=np.inf
            if variant==2:x[::2]=-0.;x[-1]=np.nextafter(dtype(0),dtype(1))
        elif dtype==np.bool_:x=rng.randint(0,2,size=count).astype(dtype)
        else:
            x=rng.randint(-20,21,size=count).astype(dtype);x[::3]=0
            if variant:x[-1]=np.iinfo(dtype).max
            if variant==2 and count>1:x[0]=np.iinfo(dtype).min
        yield x.reshape(shape,order='F')

def sparse_fixtures():
    rng=np.random.RandomState(719)
    for n,m,variant in itertools.product([1,3,9],[1,7,2000000000],range(4)):
        pointers=[0];indices=[];data=[]
        for i in range(n):
            count=[0,1,4,17][variant]
            indices.extend(rng.randint(m,size=count));data.extend(rng.normal(size=count));pointers.append(len(indices))
        values=np.array(data);values[::2]=0
        if values.size and variant==3:values[0]=np.nan
        yield csr_matrix((values,np.array(indices,dtype=np.int32),np.array(pointers,dtype=np.int32)),shape=(n,m))

def exact(actual,wanted):
    np.testing.assert_array_equal(actual,wanted)
    if np.asarray(wanted).dtype.kind=='c':
        exact(actual.real,wanted.real);exact(actual.imag,wanted.imag)
    elif np.asarray(wanted).dtype.kind=='f':
        zero=wanted==0;np.testing.assert_array_equal(np.signbit(actual[zero]),np.signbit(wanted[zero]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();before=sha(exe)
    signs=list(sign_fixtures());dense=list(dense_fixtures());sparse=list(sparse_fixtures());parts=[]
    for _,u,v,based in signs:
        n,k=(0,0) if u is None else u.shape;rows,m=(0,0) if v is None else v.shape
        parts.append('0\n'+' '.join(map(str,[n,k,rows,m,int(based),int(u is not None),int(v is not None)]))+'\n'+encoded(u)+encoded(v))
    for x in dense:
        dimensions=list(x.shape)+[1,1,1]
        parts.append('1\n'+' '.join(map(str,[DTYPES.index(x.dtype.type),x.ndim,*dimensions[:3]]))+'\n'+encoded(x))
    for x in sparse:
        parts.append('2\n'+f'{x.shape[0]} {x.shape[1]} {x.nnz}\n'+' '.join(map(str,x.indptr+1))+'\n'+
            ' '.join(map(str,x.indices+1))+'\n'+encoded(x.data))
    parts.append('3\n');total=len(parts)
    run=subprocess.run([str(exe)],input=str(total)+'\n'+''.join(parts),capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr);words=iter(run.stdout.split());checks=[];warnings_seen=[];compared=0;invariants=0
    def read(label,dtype=float):
        assert next(words)==label;count=int(next(words));return np.array([dtype(next(words)) for _ in range(count)])
    for index,(kind,original_u,original_v,based) in enumerate(signs):
        assert next(words)=='svd' and int(next(words))==index+1
        actual_u=read('u');actual_v=read('v')
        u=None if original_u is None else original_u.copy(order='F');v=None if original_v is None else original_v.copy(order='F')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');returned=svd_flip(u,v,u_based_decision=based)
        assert returned[0] is u and returned[1] is v
        if caught:warnings_seen.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        for actual,wanted in [(actual_u,u),(actual_v,v)]:
            flat=np.empty(0) if wanted is None else wanted.ravel(order='F');exact(actual,flat);compared+=actual.size
        for field in ['exact_sign_values_and_zero_signs','source_inplace_identity']:
            checks.append(dict(fixture=index,field=field,passed=True))
        if u is not None and v is not None and u.shape[1]==v.shape[0] and np.all(np.isfinite(u)) and np.all(np.isfinite(v)):
            # Component products are invariant exactly. A BLAS matmul can
            # change its reduction order when Source copies change layout.
            for j in range(u.shape[1]):
                np.testing.assert_array_equal(u[:,j,None]*v[None,j,:],original_u[:,j,None]*original_v[None,j,:])
            invariants+=1
    start=len(signs)
    for offset,x in enumerate(dense):
        index=start+offset;assert next(words)=='density' and int(next(words))==index+1
        value=read('value');np.testing.assert_array_equal(value,[density(x)])
        assert next(words)=='input';count=int(next(words));assert count==x.size
        if x.dtype.kind=='c':
            original=np.empty(count,dtype=x.dtype)
            original.real=[float(next(words)) for _ in range(count)];original.imag=[float(next(words)) for _ in range(count)]
        else:
            cast=int if x.dtype.kind in 'biu' else float
            original=np.array([cast(next(words)) for _ in range(count)],dtype=x.dtype)
        exact(original,x.ravel(order='F'));compared+=1+x.size
        for field in ['exact_density','typed_input_preservation']:checks.append(dict(fixture=index,field=field,passed=True))
    start+=len(dense)
    for offset,x in enumerate(sparse):
        index=start+offset;assert next(words)=='csr' and int(next(words))==index+1
        np.testing.assert_array_equal(read('value'),[density(x)]);exact(read('data'),x.data)
        np.testing.assert_array_equal(read('indptr',int),x.indptr+1);np.testing.assert_array_equal(read('indices',int),x.indices+1)
        compared+=1+x.nnz
        for field in ['stored_entry_density','unchanged_CSR_storage']:checks.append(dict(fixture=index,field=field,passed=True))
    assert next(words)=='none' and int(next(words))==total;np.testing.assert_array_equal(read('value'),[density(None)])
    compared+=1
    checks.append(dict(fixture=total-1,field='None_density',passed=True));assert next(words,None) is None
    guards=[]
    failures=[('missing_u',None,np.ones((2,2)),True,'requires U'),('missing_v',np.ones((2,2)),None,False,'requires V'),
        ('empty_u',np.empty((0,2)),None,True,'empty axis'),('empty_v',None,np.empty((2,0)),False,'empty axis'),
        ('u_broadcast',-np.ones((2,3)),-np.ones((2,2)),True,'broadcast into V'),
        ('v_broadcast',-np.ones((2,2)),-np.ones((3,2)),False,'broadcast into U')]
    for name,u,v,based,message in failures:
        try:svd_flip(u,v,based)
        except Exception as exc:error=str(exc)
        else:raise AssertionError(('Source accepted',name))
        result=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert result.returncode!=0 and message in result.stdout+result.stderr,(name,result.stdout,result.stderr)
        assert 'Fortran runtime error' not in result.stderr and 'SIGFPE' not in result.stderr
        guards.append(dict(case=name,source_error=error,passed=True))
    for name,x in [('empty_dense',np.empty(0)),('empty_tensor',np.empty((2,0,3))),('empty_csr',csr_matrix((0,2)))]:
        try:density(x)
        except ZeroDivisionError as exc:error=str(exc)
        else:raise AssertionError('Source accepted empty density')
        result=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert result.returncode!=0 and 'denominator is zero' in result.stdout+result.stderr
        assert 'Fortran runtime error' not in result.stderr and 'SIGFPE' not in result.stderr
        guards.append(dict(case=name,source_error=error,passed=True))
    assert sha(exe)==before;root=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,profile=args.profile,fixtures=total,svd_fixtures=len(signs),dense_fixtures=len(dense),
        csr_fixtures=len(sparse),comparison_groups=len(checks),checks=checks,compared_values=compared,
        svd_product_invariants=invariants,all_values_exact=True,source_warning_fixtures=warnings_seen,guards=guards,
        executable_sha256=before,validator_sha256=sha(__file__),source_sha256={'utils/extmath.py':sha(root/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(total,'fixtures /',len(checks),'groups /',len(guards),'Source guards: PASS',flush=True)

if __name__=='__main__':main()
