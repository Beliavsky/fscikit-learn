"""Stored-entry count dtypes, axes, strided weights and NumPy/OpenBLAS totals."""
import argparse,hashlib,json,subprocess,warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils.sparsefuncs import count_nonzero
from threadpoolctl import ThreadpoolController,threadpool_info
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16,np.complex128,np.complex64]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exact(a,b):
    a=np.asarray(a);b=np.asarray(b)
    assert a.dtype==b.dtype and a.shape==b.shape,(a.dtype,b.dtype,a.shape,b.shape)
    if a.dtype.kind=='c':exact(a.real,b.real);exact(a.imag,b.imag);return
    assert np.array_equal(a,b,equal_nan=True),(a,b)
    if a.dtype.kind=='f':assert np.array_equal(np.signbit(a[a==0]),np.signbit(b[b==0])),(a,b)

def matrix(n,cols=7,seed=27,empty=False):
    rng=np.random.RandomState(seed);counts=rng.randint(0,4,n) if cols and not empty else np.zeros(n,dtype=int)
    ptr=np.r_[0,np.cumsum(counts)].astype(np.int32);indices=rng.randint(0,max(cols,1),ptr[-1]).astype(np.int32)
    data=np.resize(np.array([0.,-0.,np.nan,np.inf,-np.inf,2.,-3.]),len(indices))
    return sp.csr_matrix((data,indices,ptr),shape=(n,cols))

def weights(dtype,n,variant):
    dtype=np.dtype(dtype);kind=dtype.kind
    if kind=='b':base=np.array([False,True],dtype=dtype)
    elif kind=='i':base=np.array([0,1,-1,np.iinfo(dtype).max,np.iinfo(dtype).min,3,-7],dtype=dtype)
    elif kind=='c':
        base=np.empty(9,dtype=dtype);base.real=[-0.,0.,1.,-2.,np.nan,np.inf,1.,-np.inf,3.]
        base.imag=[-0.,0.,2.,-3.,1.,1.,np.nan,np.inf,-2.]
    else:base=np.array([-0.,0.,1.,-2.,np.nan,np.inf,-np.inf,np.finfo(dtype).tiny,np.finfo(dtype).max],dtype=dtype)
    return np.resize(np.roll(base,variant),n)

def view(a,layout):
    if layout==0 or len(a)==0:return a.copy()
    store=np.empty(2*len(a),dtype=a.dtype)
    if layout==1:store[::2]=a;return store[::2]
    store[-1::-2]=a;return store[-1::-2]

def fixtures():
    cases=[]
    for nr,nc in [(0,0),(0,3),(3,0),(1,1),(2,3),(7,11),(17,3),(33,7)]:
        for empty in [False,True]:
            x=matrix(nr,nc,empty=empty)
            for axis in [None,0,1,-1,-2]:
                cases.append(dict(x=x,axis=axis,w=None,layout=0,threads=8))
                for tag,dtype in enumerate(DTYPES):
                    for variant in [0,3]:
                        for layout in [0,1,2]:
                            w=view(weights(dtype,nr,variant),layout)
                            cases.append(dict(x=x,axis=axis,w=w,layout=layout,threads=8))
    for n in [1,2,3,7,8,15,16,17,31,32,33,63,64,65,127,128,129,1279,1280,1281,9999,10000,10001,10007,10015,10016,10017,20001,80003]:
        x=matrix(n,seed=31);rng=np.random.RandomState(188+n)
        for dtype in [np.float64,np.complex128]:
            re=rng.normal(size=n)*rng.choice([1.,1e100,1e-100],n)
            if dtype==np.complex128:
                a=np.empty(n,dtype=dtype);a.real=re;a.imag=rng.normal(size=n)*rng.choice([1.,1e100,1e-100],n)
            else:a=re
            for layout in [0,1,2]:
                for threads in ([1,8] if n>10000 else [8]):
                    cases.append(dict(x=x,axis=None,w=view(a,layout),layout=layout,threads=threads))
    for threads in [2,3,4,16]:
        x=matrix(10007);rng=np.random.RandomState(841)
        for dtype in [np.float64,np.complex128]:
            a=rng.normal(size=10007).astype(dtype)
            if dtype==np.complex128:a.imag=rng.normal(size=10007)
            for layout in [0,1,2]:cases.append(dict(x=x,axis=None,w=view(a,layout),layout=layout,threads=threads))
    x=sp.csr_matrix((np.zeros(6),np.zeros(6,dtype=int),[0,3,3,6,6]),shape=(4,1))
    a=np.array([5.490647809269893e-27,0.,-2.351725106798703e-27,0.])
    for layout in [0,1,2]:cases.append(dict(x=x,axis=None,w=view(a,layout),layout=layout,threads=8))
    # Documented and legacy shape behavior of per-row multiplication/repeat.
    for nr in [0,1,3]:
        for empty in [False,True]:
            x=matrix(nr,empty=empty)
            for nw in [0,1,2,4]:
                for axis in [None,0,1]:
                    for dtype in [np.float64,np.complex128]:cases.append(dict(x=x,axis=axis,w=np.ones(nw,dtype=dtype),layout=0,threads=8))
    x=matrix(3)
    for axis in [2,-3]:cases.append(dict(x=x,axis=axis,w=None,layout=0,threads=8))
    return cases

def bits(a):
    a=np.asarray(a)
    def ints(v):return ' '.join(map(str,map(int,v.ravel())))
    if a.dtype.kind=='c':return bits(a.real)+bits(a.imag)
    if a.dtype.kind=='f':return [ints(np.ascontiguousarray(a).view(np.int64 if a.dtype.itemsize==8 else np.int32))]
    return [ints(a)]

def encode(c):
    x=c['x'];w=c['w'];tag=-1 if w is None else next(i for i,d in enumerate(DTYPES) if np.dtype(d)==w.dtype)
    axis=9 if c['axis'] is None else c['axis'];n=0 if w is None else len(w)
    lines=[f'{axis} {x.shape[0]} {x.shape[1]} {x.nnz} {tag} {n} {c["layout"]} {c["threads"]}',
        ' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1))]+bits(x.data)
    if w is not None:lines+=bits(w)
    return lines

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',default='checked');args=ap.parse_args();exe=args.executable.resolve();before=sha(exe);validator_before=sha(__file__)
    controller=ThreadpoolController();cases=fixtures();accepted=[];failures=[];warns=[]
    for index,c in enumerate(cases):
        with controller.limit(limits=c['threads'],user_api='blas'),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:wanted=count_nonzero(c['x'],axis=c['axis'],sample_weight=c['w'])
            except (ValueError,TypeError) as e:failures.append((c,type(e).__name__,str(e)));continue
        if caught:warns.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        accepted.append((c,np.asarray(wanted)))
    lines=[str(len(accepted))]
    for c,_ in accepted:lines+=encode(c)
    run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr)
    words=iter(run.stdout.split());checks=[];compared=0;categories={}
    def read_ints(n):return np.array([int(next(words)) for _ in range(n)],dtype=np.int64)
    def read_values():
        assert next(words)=='values';tag,n=int(next(words)),int(next(words));a=read_ints(n);dtype=np.dtype(DTYPES[tag])
        if dtype.kind=='c':
            b=read_ints(n);out=np.empty(n,dtype=dtype);out.real=a.view(np.float64);out.imag=b.view(np.float64);return out
        if dtype.kind=='f':return a.view(dtype)
        return a.astype(dtype)
    for index,(c,wanted) in enumerate(accepted):
        assert next(words)=='case' and int(next(words))==index+1
        a=read_values().reshape(wanted.shape)
        try:exact(a,wanted)
        except AssertionError as e:raise AssertionError((index,c['axis'],None if c['w'] is None else c['w'].dtype.name,c['x'].shape,c['layout'],c['threads'],a,wanted)) from e
        assert next(words)=='unchanged_CSR';dims=[int(next(words)) for _ in range(3)];assert dims==[*c['x'].shape,c['x'].nnz]
        if c['w'] is not None:
            assert next(words)=='unchanged_weights';tag,n=int(next(words)),int(next(words));assert np.dtype(DTYPES[tag])==c['w'].dtype and n==len(c['w'])
        compared+=a.size
        name=('total' if c['axis'] is None else 'axis'+str(c['axis']))+('_unweighted' if c['w'] is None else '_'+c['w'].dtype.name)
        categories[name]=categories.get(name,0)+1
        for field in ['dtype_shape_exact_values_signed_zeros_nan_components','CSR_input_bits_unchanged','weights_input_bits_unchanged']:
            checks.append(dict(fixture=index,field=field,passed=True))
    assert next(words,None) is None
    def check_failure(record):
        c,kind,message=record;p=subprocess.run([str(exe)],input='\n'.join(['1']+encode(c))+'\n',capture_output=True,text=True)
        expected='axis' if c['axis'] not in [None,0,1,-1,-2] else 'complex sample_weight' if c['w'] is not None and c['w'].dtype.kind=='c' and c['axis'] in [0,-2] and c['x'].nnz>0 and len(c['w'])==c['x'].shape[0] else 'sample_weight length'
        assert p.returncode!=0 and expected in p.stdout+p.stderr and 'SIGFPE' not in p.stderr,(c,message,p.stdout,p.stderr)
        return dict(input_sha256=hashlib.sha256('\n'.join(encode(c)).encode()).hexdigest(),source_error=kind,source_message=message,passed=True)
    with ThreadPoolExecutor(max_workers=4) as pool:guards=list(pool.map(check_failure,failures))
    p=subprocess.run([str(exe),'invalid_csr'],capture_output=True,text=True);assert p.returncode!=0 and 'column index' in p.stdout+p.stderr
    native_guards=[dict(case='invalid_csr',passed=True)]
    for threads in [0,65]:
        c=dict(x=matrix(3),axis=None,w=None,layout=0,threads=threads)
        p=subprocess.run([str(exe)],input='\n'.join(['1']+encode(c))+'\n',capture_output=True,text=True)
        assert p.returncode!=0 and 'reference BLAS threads' in p.stdout+p.stderr
        native_guards.append(dict(case='reference_threads_'+str(threads),passed=True))
    assert sha(exe)==before and sha(__file__)==validator_before
    report=dict(verification_complete=True,profile=args.profile,total_fixtures=len(cases),fixtures=len(accepted),
        comparison_groups=len(checks),compared_values=compared,checks=checks,categories=categories,
        all_values_dtype_signed_zeros_nan_components_exact=True,source_warning_fixtures=warns,guards=guards,
        native_guards=native_guards,reference_threadpools=threadpool_info(),
        executable_sha256=before,validator_sha256=validator_before,
        source_sha256={'utils/sparsefuncs.py':sha(Path(sklearn.__file__).parent/'utils/sparsefuncs.py')})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(accepted),'fixtures /',len(checks),'groups /',compared,'values /',len(guards),'Source guards: PASS',flush=True)
if __name__=='__main__':main()
