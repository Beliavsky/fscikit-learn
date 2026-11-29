"""CSR extrema and typed in-place scales against installed sklearn/SciPy."""
import argparse,hashlib,json,subprocess,warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.utils.sparsefuncs import min_max_axis,inplace_row_scale,inplace_column_scale,inplace_csr_row_scale,inplace_csr_column_scale
DTYPES=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16,np.complex128,np.complex64]
OPS=[None,inplace_row_scale,inplace_column_scale,inplace_csr_row_scale,inplace_csr_column_scale]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exact(a,b):
    a=np.asarray(a);b=np.asarray(b)
    assert a.dtype==b.dtype and a.shape==b.shape,(a.dtype,b.dtype,a.shape,b.shape)
    assert np.array_equal(a,b,equal_nan=True),(a,b)
    if a.dtype.kind=='f':assert np.array_equal(np.signbit(a[a==0]),np.signbit(b[b==0])),(a,b)

def matrices():
    rng=np.random.RandomState(1803);out=[]
    for nr,nc in [(0,0),(0,3),(3,0),(1,1),(1,3),(3,1),(2,3),(7,11),(19,17)]:
        out.append(sp.csr_matrix((nr,nc)))
        if nr*nc:
            a=rng.choice([-3.,-0.,0.,1.,4.,np.nan,np.inf,-np.inf],(nr,nc));out.append(sp.csr_matrix(a))
            count=min(131,5*nr*nc);rows=np.sort(rng.randint(0,nr,count));ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=nr))].astype(np.int32)
            cols=rng.randint(0,nc,count).astype(np.int32);data=rng.choice([-0.,0.,-2.,3.,1e16,1.,-1e16,np.nan,np.inf,-np.inf],count)
            out.append(sp.csr_matrix((data,cols,ptr),shape=(nr,nc)))
    for a in [np.array([[-0.,-0.],[0.,0.]]),np.full((2,2),np.nan),np.array([[np.nan,0],[0,np.nan]])]:
        nr,nc=a.shape;out.append(sp.csr_matrix((a.ravel(),np.tile(np.arange(nc),nr),np.arange(nr+1)*nc),shape=(nr,nc)))
    for length in [15,16,17,31,32,33,63,64,65,127,128,129]:
        for seed in range(12):
            r=np.random.RandomState(seed);cols=r.randint(0,7,2*length).astype(np.int32)
            # One already ordered row must also be sorted when another is unordered.
            cols[:length]=np.sort(cols[:length]);data=r.choice([1e16,1.,-1e16,2.,-3.,-0.,1e300,-1e300],2*length)
            out.append(sp.csr_matrix((data,cols,[0,length,2*length]),shape=(2,7)))
    return out

def fixtures():
    cases=[]
    for x in matrices():
        for axis in [0,1,-1,-2]:
            for ignore in [False,True]:cases.append(dict(op=0,x=x,axis=axis,ignore=ignore,tag=0,scale=None))
    for x in matrices()[:30]:
        for op in [1,2,3,4]:
            length=x.shape[0] if op in [1,3] else x.shape[1]
            for tag,dtype in enumerate(DTYPES):
                kind=np.dtype(dtype).kind
                if kind=='b':base=[False,True]
                elif kind=='i':base=[0,1,-1,np.iinfo(dtype).min,np.iinfo(dtype).max]
                elif kind=='c':base=[0,1,complex(1,0),complex(0,1),complex(1,np.nan)]
                else:base=[-0.,0.,1.,-2.,np.nan,np.inf,-np.inf,np.finfo(dtype).max,np.finfo(dtype).tiny]
                scale=np.resize(np.array(base,dtype=dtype),length)
                cases.append(dict(op=op,x=x,axis=0,ignore=False,tag=tag,scale=scale))
    # Explicit scaling boundaries and every real IEEE exponent with mantissa limits.
    for dtype in [np.float64,np.float32]:
        mantissa=52 if dtype==np.float64 else 23;exponents=2047 if dtype==np.float64 else 255
        unsigned=np.uint64 if dtype==np.float64 else np.uint32
        bits=[(sign<<(8*np.dtype(dtype).itemsize-1))|(exponent<<mantissa)|fraction
            for sign in [0,1] for exponent in range(exponents) for fraction in [0,1,(1<<mantissa)-1]]
        factors=np.array(bits,dtype=unsigned).view(dtype);n=len(factors)
        data=np.resize(np.array([0.,-0.,1.,-1.,1.25,np.finfo(float).tiny,np.finfo(float).max,np.nan,np.inf]),n)
        for op in [1,2,3,4]:
            x=sp.csr_matrix((data,np.arange(n),[0,n]),shape=(1,n)) if op in [2,4] else sp.csr_matrix((data,np.zeros(n,dtype=int),np.arange(n+1)),shape=(n,1))
            cases.append(dict(op=op,x=x,axis=0,ignore=False,tag=DTYPES.index(dtype),scale=factors))
    x=sp.csr_matrix([[1.,2.],[0,3.]])
    for axis in [2,-3]:cases.append(dict(op=0,x=x,axis=axis,ignore=False,tag=0,scale=None))
    for op in [1,2,3,4]:
        for n in [0,1,3]:cases.append(dict(op=op,x=x,axis=0,ignore=False,tag=0,scale=np.ones(n)))
    return cases

def bits(a):
    a=np.asarray(a);kind=a.dtype.kind
    def ints(v):return ' '.join(map(str,map(int,v.ravel(order='F'))))
    if kind=='c':return bits(a.real)+bits(a.imag)
    if kind=='f':return [ints(np.ascontiguousarray(a).view(np.int64 if a.dtype.itemsize==8 else np.int32))]
    return [ints(a)]

def encode(c):
    x=c['x'];s=c['scale'];ns=0 if s is None else len(s)
    lines=[f'{c["op"]} {c["axis"]} {int(c["ignore"])} {x.shape[0]} {x.shape[1]} {x.nnz} {c["tag"]} {ns}',
        ' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1))]+bits(x.data)
    if s is not None:lines+=bits(s)
    return lines

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',default='checked');args=ap.parse_args();exe=args.executable.resolve();before=sha(exe);validator_before=sha(__file__)
    cases=fixtures();accepted=[];failures=[];warns=[]
    for index,c in enumerate(cases):
        x=c['x'].copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if c['op']==0:wanted=min_max_axis(x,c['axis'],ignore_nan=c['ignore'])
                else:OPS[c['op']](x,c['scale']);wanted=None
            except (ValueError,TypeError,AssertionError) as e:failures.append((c,type(e).__name__,str(e)));continue
        if caught:warns.append(dict(fixture=index,messages=[str(w.message) for w in caught]))
        accepted.append((c,wanted,x))
    lines=[str(len(accepted))]
    for c,*_ in accepted:lines+=encode(c)
    run=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-3000:],run.stderr)
    words=iter(run.stdout.split());checks=[];compared=0;categories={};mutated=0;canonicalized=0
    def read_ints(n):return np.array([int(next(words)) for _ in range(n)],dtype=np.int64)
    def read_array():return read_ints(int(next(words))).view(np.float64)
    for index,(c,wanted,reference) in enumerate(accepted):
        assert next(words)=='case' and int(next(words))==index+1
        if c['op']==0:
            for field,b in zip(['minimum','maximum'],wanted):
                a=read_array()
                try:exact(a,b)
                except AssertionError as e:raise AssertionError((index,c,field,a,b)) from e
                compared+=a.size;checks.append(dict(fixture=index,field=field,passed=True))
        count=int(next(words));assert count==reference.nnz
        ptr=read_ints(reference.shape[0]+1)-1;cols=read_ints(count)-1;data=read_array()
        assert np.array_equal(ptr,reference.indptr) and np.array_equal(cols,reference.indices)
        try:exact(data,reference.data)
        except AssertionError as e:raise AssertionError((index,c,data,reference.data)) from e
        compared+=ptr.size+cols.size+data.size
        for field in ['CSR_pointer_index_storage','CSR_exact_data_signed_zeros_and_nan_components']:
            checks.append(dict(fixture=index,field=field,passed=True))
        original=c['x'];mutated+=not(np.array_equal(original.indptr,reference.indptr) and np.array_equal(original.indices,reference.indices) and np.array_equal(original.data,reference.data,equal_nan=True))
        canonicalized+=c['op']==0 and not(np.array_equal(original.indptr,reference.indptr) and np.array_equal(original.indices,reference.indices))
        category=('extrema_axis'+str(c['axis'])+('_ignore_nan' if c['ignore'] else '')) if c['op']==0 else 'scale_op'+str(c['op'])+'_'+np.dtype(DTYPES[c['tag']]).name
        categories[category]=categories.get(category,0)+1
    assert next(words,None) is None
    def check_failure(record):
        c,kind,message=record
        p=subprocess.run([str(exe)],input='\n'.join(['1']+encode(c))+'\n',capture_output=True,text=True)
        expected='zero-size' if c['op']==0 and c['axis'] in [0,1,-1,-2] else 'axis' if c['op']==0 else 'length' if len(c['scale'])!=c['x'].shape[0 if c['op'] in [1,3] else 1] else 'dtype'
        assert p.returncode!=0 and expected in p.stdout+p.stderr and 'SIGFPE' not in p.stderr,(c,message,p.stdout,p.stderr)
        return dict(input_sha256=hashlib.sha256('\n'.join(encode(c)).encode()).hexdigest(),source_error=kind,source_message=message,passed=True)
    with ThreadPoolExecutor(max_workers=4) as pool:guards=list(pool.map(check_failure,failures))
    p=subprocess.run([str(exe),'invalid_csr'],capture_output=True,text=True)
    assert p.returncode!=0 and 'column index' in p.stdout+p.stderr
    assert sha(exe)==before and sha(__file__)==validator_before
    report=dict(verification_complete=True,profile=args.profile,total_fixtures=len(cases),fixtures=len(accepted),
        comparison_groups=len(checks),compared_values=compared,checks=checks,categories=categories,mutated_CSR_cases=mutated,
        canonicalized_CSR_cases=canonicalized,all_values_and_signed_zeros_exact=True,source_warning_fixtures=warns,guards=guards,
        native_guards=[dict(case='invalid_csr',passed=True)],executable_sha256=before,validator_sha256=validator_before,
        source_sha256={p:sha(Path(sklearn.__file__).parent/p) for p in ['utils/sparsefuncs.py','utils/fixes.py']})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(accepted),'fixtures /',len(checks),'groups /',compared,'values /',len(guards),'Source guards: PASS',flush=True)
if __name__=='__main__':main()
