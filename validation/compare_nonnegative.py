"""Exact installed-sklearn make_nonnegative dtype, rank and CSR mutation references."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils.extmath import make_nonnegative
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16,np.complex128,np.complex64]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exact(a,b):
    a=np.asarray(a);b=np.asarray(b)
    assert a.dtype==b.dtype and a.shape==b.shape,(a.dtype,b.dtype,a.shape,b.shape)
    if a.dtype.kind=='c':exact(a.real,b.real);exact(a.imag,b.imag);return
    assert np.array_equal(a,b,equal_nan=True),(a,b)
    if a.dtype.kind=='f':assert np.array_equal(np.signbit(a[a==0]),np.signbit(b[b==0])),(a,b)

def fixtures():
    thresholds=[None]
    for dtype in DTYPES:
        kind=np.dtype(dtype).kind
        values=[False,True] if kind=='b' else [0,1,np.iinfo(dtype).max] if kind=='i' else [0,1,np.nan,np.inf,-np.inf]
        if kind=='c':values += [complex(0,-1),complex(0,1),complex(1,np.nan)]
        thresholds += [dtype(v) for v in values]
    cases=[]
    for tag,dtype in enumerate(DTYPES):
        kind=np.dtype(dtype).kind
        if kind=='b':arrays=[np.array([False,True,False,True]),np.ones(4,dtype=bool)]
        elif kind=='i':
            info=np.iinfo(dtype);arrays=[np.array([-2,0,3,7],dtype=dtype),np.array([info.min,info.max,0,1],dtype=dtype)]
            if dtype==np.int64:arrays += [np.array([2**53+1,2**53+2,2**54+1,2**54+2],dtype=dtype)]
        else:
            arrays=[np.array([-2.,-0.,3.,7.],dtype=dtype),np.array([-np.inf,0.,1.,np.inf],dtype=dtype),
                np.array([np.nan,-2.,0.,1.],dtype=dtype),np.array([np.finfo(dtype).tiny,-np.finfo(dtype).max,0.,np.finfo(dtype).max],dtype=dtype)]
            if kind=='c':
                for values in [[complex(-1,3),complex(-1,-2),complex(0,-0.),complex(0,0)],
                    [complex(1,np.nan),complex(-2,0),complex(0,np.inf),complex(-3,-1)],
                    [complex(-1,np.nan),complex(2,0),complex(0,-np.inf),complex(1,np.nan)]]:
                    arrays.append(np.array(values,dtype=dtype))
        for v in arrays:
            for shape in [(),(4,),(2,2),(1,2,2)]:
                a=np.array(v[0] if shape==() else v.reshape(shape,order='F'),dtype=dtype,order='F')
                for t in thresholds:cases.append((tag,a,t))
    rng=np.random.RandomState(301)
    for i in range(64):
        n=1+i%5;m=[1,2,11,100000000][i%4];count=[0,1,4,16,17,31,32,63][i%8]
        rows=np.sort(rng.randint(0,n,count));ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=n))].astype(np.int32)
        cols=rng.randint(0,m,count).astype(np.int32);data=rng.choice([0.,-0.,-2.,3.,1e16,1.,-1e16],count)
        if count>3:cols[:3]=0;data[:3]=[-2,3,-0.]
        if i%11==0 and count:data[-1]=np.nan
        if i%13==0 and count:data[-1]=np.inf
        a=sp.csr_matrix((data,cols,ptr),shape=(n,m))
        for t in [None,np.float64(-np.inf),np.float64(0),np.float64(np.inf),np.float64(np.nan)]:cases.append((9,a,t))
    # Empty reductions are Source errors, unlike safe_sqr's validation policy.
    for a in [np.empty(0),np.empty((2,0)),np.empty((0,2,1)),sp.csr_matrix((0,3)),sp.csr_matrix((2,0))]:
        cases.append((9 if sp.issparse(a) else 0,a,None))
    return cases

def encode_values(a):
    a=np.asarray(a);kind=a.dtype.kind
    def ints(v):return ' '.join(map(str,map(int,v.ravel(order='F'))))
    if kind=='c':return encode_values(a.real)+encode_values(a.imag)
    if kind=='f':return [ints(np.ascontiguousarray(a.ravel(order='F')).view(np.int64 if a.dtype.itemsize==8 else np.int32))]
    return [ints(a)]

def encode(case):
    tag,a,t=case;dims=list(a.shape)+[1]*(3-a.ndim)
    if sp.issparse(a):dims=[a.shape[0],a.shape[1],1]
    tt=-1 if t is None else next(i for i,d in enumerate(DTYPES) if np.dtype(d)==np.asarray(t).dtype)
    lines=[f'{tag} {a.ndim} {dims[0]} {dims[1]} {dims[2]} {tt}']
    if t is not None:lines+=encode_values(t)
    if tag==9:lines += [str(a.nnz),' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1))]+encode_values(a.data)
    else:lines+=encode_values(a)
    return lines

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',default='checked');args=ap.parse_args();exe=args.executable.resolve();before=sha(exe)
    accepted=[];failures=[];warnings_seen=[];cases=fixtures()
    for index,case in enumerate(cases):
        tag,a,t=case;reference=a.copy(order='F') if tag!=9 else a.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:wanted=make_nonnegative(reference) if t is None else make_nonnegative(reference,t)
            except (ValueError,TypeError) as e:failures.append((case,type(e).__name__,str(e)));continue
        if caught:warnings_seen.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        accepted.append((case,wanted,reference,wanted is reference))
    lines=[str(len(accepted))]
    for case,*_ in accepted:lines+=encode(case)
    run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-3000:],run.stderr)
    words=iter(run.stdout.split());checks=[];compared=0;categories={};same=0;promoted=0;csr_mutated=0
    def read_ints(n):return np.array([int(next(words)) for _ in range(n)],dtype=np.int64)
    def read_values():
        assert next(words)=='values';tag,n=int(next(words)),int(next(words));dtype=np.dtype(DTYPES[tag]);a=read_ints(n)
        if dtype.kind=='c':
            b=read_ints(n);rt=np.float64 if dtype.itemsize==16 else np.float32;it=np.int64 if dtype.itemsize==16 else np.int32
            out=np.empty(n,dtype=dtype);out.real=a.astype(it).view(rt);out.imag=b.astype(it).view(rt);return out
        if dtype.kind=='f':return a.astype(np.int64 if dtype.itemsize==8 else np.int32).view(dtype)
        return a.astype(dtype)
    for index,(case,wanted,reference,identity) in enumerate(accepted):
        tag,a,t=case;assert next(words)=='case' and int(next(words))==index+1
        same+=identity
        if tag==9:
            assert next(words)=='csr';n,m,k=[int(next(words)) for _ in range(3)]
            assert (n,m,k)==(*wanted.shape,wanted.nnz)
            ptr=read_ints(n+1)-1;cols=read_ints(k)-1;data=read_values()
            exact(ptr.astype(np.int32),wanted.indptr);exact(cols.astype(np.int32),wanted.indices);exact(data,wanted.data)
            assert next(words)=='input';p=read_ints(n+1)-1;c=read_ints(k)-1;v=read_values()
            exact(p.astype(np.int32),reference.indptr);exact(c.astype(np.int32),reference.indices);exact(v,reference.data)
            csr_mutated+=not(np.array_equal(a.indptr,reference.indptr) and np.array_equal(a.indices,reference.indices) and a.nnz==reference.nnz)
            compared+=2*(n+1+2*k);category='csr'
        else:
            assert next(words)=='dense';rank,n,m,k=[int(next(words)) for _ in range(4)];assert rank==a.ndim and n*m*k==a.size
            out=read_values().reshape(a.shape,order='F')
            try:exact(out,wanted)
            except AssertionError as error:raise AssertionError((index,a,t,out,wanted)) from error
            assert next(words)=='input';original=read_values().reshape(a.shape,order='F');exact(original,reference);exact(reference,a)
            promoted+=out.dtype!=a.dtype;compared+=2*a.size;category=a.dtype.name+'_rank'+str(rank)
        categories[category]=categories.get(category,0)+1
        for field in ['shape_dtype_exact_values_signed_zero_nan_components','input_state_and_CSR_canonicalization','owned_result_and_source_identity_policy']:
            checks.append(dict(fixture=index,field=field,passed=True))
    assert next(words,None) is None;guards=[]
    for case,error,message in failures:
        p=subprocess.run([str(exe)],input='\n'.join(['1']+encode(case))+'\n',capture_output=True,text=True)
        expected='empty' if 'zero-size' in message else 'cannot subtract logical' if 'boolean subtract' in message else 'cannot make a sparse matrix'
        assert p.returncode!=0 and expected in p.stdout+p.stderr and 'SIGFPE' not in p.stderr,(case,message,p.stdout,p.stderr)
        guards.append(dict(input_sha256=hashlib.sha256('\n'.join(encode(case)).encode()).hexdigest(),
            source_error=error,source_message=message.splitlines()[0],passed=True))
    assert sha(exe)==before
    report=dict(verification_complete=True,profile=args.profile,total_fixtures=len(cases),fixtures=len(accepted),
        comparison_groups=len(checks),compared_values=compared,checks=checks,categories=categories,
        source_identity_results=same,promoted_outputs=promoted,canonicalized_CSR_inputs=csr_mutated,
        all_values_dtype_signed_zeros_nan_components_exact=True,source_warning_fixtures=warnings_seen,guards=guards,
        executable_sha256=before,validator_sha256=sha(__file__),
        source_sha256={'utils/extmath.py':sha(Path(sklearn.__file__).parent/'utils/extmath.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(accepted),'fixtures /',len(checks),'groups /',compared,'values /',len(guards),'Source guards: PASS',flush=True)
if __name__=='__main__':main()
