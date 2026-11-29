"""Exact safe_sqr dtype/storage/ownership references against installed sklearn."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils import safe_sqr
DTYPES=[np.float64,np.float32,np.int8,np.int16,np.int32,np.int64,np.bool_]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exact(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape,(a.dtype,b.dtype,a.shape,b.shape)
    assert np.array_equal(a,b,equal_nan=True),[(int(i),a.flat[i].item(),b.flat[i].item()) for i in np.flatnonzero(a.ravel()!=b.ravel())[:12]]
    if a.dtype.kind=='f':assert np.array_equal(np.signbit(a[a==0]),np.signbit(b[b==0]))

def fixtures():
    rng=np.random.RandomState(837)
    def sample(dtype,n):
        dtype=np.dtype(dtype)
        if dtype.kind=='f':
            u=np.uint64 if dtype.itemsize==8 else np.uint32
            # Draw all finite exponents, signs and mantissas, including subnormals.
            raw=rng.bytes(n*dtype.itemsize);a=np.frombuffer(raw,dtype=u).copy().view(dtype)
            a[~np.isfinite(a)]=0;return a
        if dtype.kind=='b':return rng.randint(0,2,n).astype(dtype)
        return np.frombuffer(rng.bytes(n*dtype.itemsize),dtype=dtype).copy()
    cases=[]
    for tag,dtype in enumerate(DTYPES):
        dtype=np.dtype(dtype)
        if dtype.kind=='f':
            info=np.finfo(dtype);v=np.array([-0.,0.,-1.,1.,1.25,-2.75,info.max,-info.max,info.tiny,-info.tiny,
                np.nextafter(dtype.type(0),dtype.type(1)),np.sqrt(info.max),np.sqrt(info.tiny),2.**31,2.**63,1e-12],dtype=dtype)
        elif dtype.kind=='b':v=np.array([True,False]*8)
        else:
            info=np.iinfo(dtype);v=np.array([info.min,info.max,0,1,-1,2,-2,3,7,11,12,31,63,127,info.max//2,info.min//2],dtype=dtype)
        arrays=[v,v.reshape(1,-1),v.reshape(-1,1),v.reshape(4,4)]
        for n in [1,3,17,129]:
            arrays += [sample(dtype,n),sample(dtype,n).reshape(1,n),sample(dtype,3*n).reshape(3,n),sample(dtype,2*n).reshape(n,2)]
        if dtype.kind=='f':
            mantissa=52 if dtype.itemsize==8 else 23;exponents=2047 if dtype.itemsize==8 else 255
            unsigned=np.uint64 if dtype.itemsize==8 else np.uint32
            raw=[(sign<<(8*dtype.itemsize-1))|(exp<<mantissa)|fraction
                for sign in [0,1] for exp in range(exponents) for fraction in [0,1,(1<<mantissa)-1]]
            full=np.array(raw,dtype=unsigned).view(dtype);arrays += [full,full.reshape(6,-1)]
        if dtype.kind=='i' and dtype.itemsize<=2:
            full=np.arange(np.iinfo(dtype).min,np.iinfo(dtype).max+1,dtype=np.int32).astype(dtype)
            arrays += [full,full.reshape(16,-1)]
        if dtype.kind=='i' and dtype.itemsize>=4:
            full=sample(dtype,16384);arrays += [full,full.reshape(128,128)]
        for a in arrays:
            for copy in ([True] if tag==6 else [True,False]):cases.append((tag,a,copy))
    for i in range(64):
        n=1+i%7;m=[1,2,13,100000000][i%4];count=i%31
        rows=np.sort(rng.randint(0,n,count));ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=n))].astype(np.int32)
        cols=rng.randint(0,m,count).astype(np.int32);values=sample(np.float64,count)
        if count>2:cols[:3]=0;values[:3]=[2.,-3.,-0.]
        a=sp.csr_matrix((values,cols,ptr),shape=(n,m))
        for copy in [True,False]:cases.append((7,a,copy))
    return cases

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',default='checked');args=ap.parse_args();exe=args.executable.resolve();before=sha(exe)
    cases=fixtures();lines=[str(len(cases))]
    def values(a):return ' '.join(str(int(x)) if a.dtype.kind in 'biu' else format(float(x),'.20e') for x in a.ravel(order='F'))
    for tag,a,copy in cases:
        shape=a.shape if a.ndim==2 else (len(a),1)
        lines.append(f'{tag} {a.ndim} {0 if copy else 1} {shape[0]} {shape[1]}')
        if tag==7:lines += [str(a.nnz),' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),values(a.data)]
        else:lines.append(values(a))
    run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr)
    words=iter(run.stdout.split());checks=[];compared=0;warns=[];counts={}
    def read(dtype,n):
        kind=np.dtype(dtype).kind;cast=int if kind in 'biu' else float
        return np.array([cast(next(words)) for _ in range(n)],dtype=dtype)
    for i,(tag,a,copy) in enumerate(cases):
        original=a.copy();reference=a.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');wanted=safe_sqr(reference,copy=copy)
        if caught:warns.append(dict(fixture=i,messages=[str(w.message) for w in caught]))
        assert (wanted is reference)==(not copy)
        assert next(words)=='case' and int(next(words))==i+1
        if tag==7:
            assert next(words)=='csr';n,m,k=[int(next(words)) for _ in range(3)]
            assert (n,m,k)==(*a.shape,a.nnz)
            ptr=read(np.int32,n+1)-1;cols=read(np.int32,k)-1;data=read(np.float64,k)
            exact(ptr,wanted.indptr);exact(cols,wanted.indices);exact(data,wanted.data)
            assert next(words)=='input';ip=read(np.int32,n+1)-1;ic=read(np.int32,k)-1;iv=read(np.float64,k)
            exact(ip,reference.indptr);exact(ic,reference.indices);exact(iv,reference.data)
            exact(wanted.indptr,original.indptr);exact(wanted.indices,original.indices)
            compared+=2*(n+1+2*k);category='csr_copy' if copy else 'csr_inplace'
        else:
            assert next(words)=='dense';t,rank,n,m=[int(next(words)) for _ in range(4)]
            assert rank==a.ndim and n*m==a.size
            actual=read(DTYPES[t],n*m).reshape(a.shape,order='F')
            try:exact(actual,wanted)
            except AssertionError as e:raise AssertionError((i,a.dtype.name,a.shape,copy,str(e))) from e
            assert next(words)=='input';actual_input=read(a.dtype,n*m).reshape(a.shape,order='F');exact(actual_input,reference)
            compared+=2*a.size;category=a.dtype.name+('_copy' if copy else '_inplace')
        counts[category]=counts.get(category,0)+1
        for field in ['dtype_shape_exact_values_and_signed_zero','input_ownership_or_inplace_state','strided_or_CSR_storage_preserved']:
            checks.append(dict(fixture=i,field=field,passed=True))
    assert next(words,None) is None;guards=[]
    invalid=[('empty_vector',np.empty(0),True,'nonempty'),('empty_rows',np.empty((0,2)),False,'nonempty'),
        ('empty_columns',np.empty((2,0),dtype=int),False,'nonempty'),('nan',np.array([np.nan]),True,'finite'),
        ('inf',np.array([np.inf]),False,'finite'),('bool_inplace',np.array([True,False]),False,'logical'),
        ('csr_empty_rows',sp.csr_matrix((0,3)),True,'nonempty'),('csr_empty_columns',sp.csr_matrix((2,0)),False,'nonempty'),
        ('csr_nan',sp.csr_matrix(([np.nan],[0],[0,1]),shape=(1,2)),True,'finite'),
        ('csr_inf',sp.csr_matrix(([np.inf],[0],[0,1]),shape=(1,2)),False,'finite')]
    for name,a,copy,message in invalid:
        try:safe_sqr(a,copy=copy)
        except (ValueError,TypeError) as error:source_error=str(error).splitlines()[0]
        else:raise AssertionError(name)
        p=subprocess.run([str(exe),name],capture_output=True,text=True)
        assert p.returncode!=0 and message in p.stdout+p.stderr and 'SIGFPE' not in p.stderr
        guards.append(dict(case=name,source_failure=source_error,passed=True))
    p=subprocess.run([str(exe),'csr_invalid'],capture_output=True,text=True)
    assert p.returncode!=0 and 'column index' in p.stdout+p.stderr
    assert sha(exe)==before
    report=dict(verification_complete=True,profile=args.profile,fixtures=len(cases),categories=counts,
        comparison_groups=len(checks),compared_values=compared,checks=checks,all_values_dtype_and_signed_zeros_exact=True,
        source_warning_fixtures=warns,guards=guards,native_guards=[dict(case='csr_invalid',passed=True)],
        executable_sha256=before,validator_sha256=sha(__file__),
        source_sha256={'utils/extmath.py':sha(Path(sklearn.__file__).parent/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(cases),'fixtures /',len(checks),'groups /',compared,'values: PASS',flush=True)
if __name__=='__main__':main()
