"""Direct public RBF/poly/sigmoid kernels, constraints and legacy gamma arrays."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
from compare_cosine_csr import fixtures as base_fixtures
from compare_paired_sparse import raw
ROOT=Path(__file__).resolve().parents[1]
DTYPES={np.dtype(t):i for i,t in enumerate([np.float64,np.float32,np.int32,np.int64,np.bool_,np.complex128,np.int8,np.int16],1)}
FUNCTIONS=[pw.rbf_kernel,pw.polynomial_kernel,pw.sigmoid_kernel]

def fixtures():
    for x,y,storage in base_fixtures():
        modes=[storage]
        if storage==0:modes+=[4]
        if storage==3:modes+=[5,6,7]
        for mode in modes:
            for kind in [1,2,3]:yield x.copy(),y.copy(),mode,kind,None,None,None
    types=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16]
    for seed,n,m,p in [(7,3,5,7),(42,7,3,31)]:
        rng=np.random.RandomState(seed);x=raw(rng,n,p,2,1.);y=raw(rng,m,p,1,1.)
        x.data=rng.normal(size=x.nnz);y.data=rng.normal(size=y.nnz)
        for storage in range(8):
            right=n if storage in [3,5,6,7] else m
            for kind in [1,2,3]:
                for d,g,c in [(None,None,None),(1,0.,-2.),(2,.25,0.),(np.float32(1.5),np.float32(.5),-1.),
                              (True,True,False),(np.int64(9007199254740993),np.int64(7),np.int64(-3)),(3,-0.,-0.)]:
                    yield x.copy(),y.copy(),storage,kind,d if kind==2 else None,g,c if kind!=1 else None
                for dtype in types:
                    for g in [np.array(-1.,dtype=dtype),np.array([1],dtype=dtype),
                              (np.arange(right)-1).astype(dtype),(np.arange(n)-2).astype(dtype)[:,None],
                              (np.arange(n*right).reshape(n,right)%5-2).astype(dtype)]:
                        yield x.copy(),y.copy(),storage,kind,1.5 if kind==2 else None,g,-1.5 if kind!=1 else None
                for g in [np.resize(np.array([0.,-0.,np.nan,np.inf,-np.inf]),right),
                          np.resize(np.array([np.nan,0.,np.inf]),n)[:,None]]:
                    yield x.copy(),y.copy(),storage,kind,None,g,None
                for g in [-1.,np.nan,np.inf,-np.inf,np.ones(right+1),np.ones((n+1,right)),
                          np.ones((1,n,right)),np.ones(0),np.ones(right,np.complex128),1+0j]:
                    yield x.copy(),y.copy(),storage,kind,None,g,None
                if kind==2:
                    for d in [-1.,0.,.5,np.nan,np.inf,-np.inf,False,np.array(2.),np.array([2.]),1+0j]:
                        yield x.copy(),y.copy(),storage,kind,d,None,None
                if kind!=1:
                    for c in [np.nan,np.inf,-np.inf,np.array(1.),np.array([1.]),1+0j]:
                        yield x.copy(),y.copy(),storage,kind,None,None,c
    # Dtype negation happens before RBF float64 multiplication, including min-int wrap.
    x=sp.csr_matrix([[0.]]);y=sp.csr_matrix([[1.]])
    for dtype in [np.int8,np.int16,np.int32,np.int64]:
        for value in [np.iinfo(dtype).min,np.iinfo(dtype).max]:
            for g in [dtype(value),np.array([value],dtype=dtype),np.array([[value]],dtype=dtype)]:
                for kind in [1,2,3]:yield x.copy(),y.copy(),0,kind,None,g,None
    # Dedicated signed-zero and large integer-degree cases.
    x=sp.csr_matrix([[1.]]);y=sp.csr_matrix([[-1.]])
    for storage in [0,1,2,4]:
        for d in [1,2,3,1.5,2**53-1,2**53+1,np.int64(2**63-1)]:
            for kind in [2,3]:
                yield x.copy(),y.copy(),storage,kind,d if kind==2 else None,0.,-0.
        for d in [2**53-1,2**53+1,np.int64(2**63-1)]:
            yield x.copy(),y.copy(),storage,2,d,1.,0.

def wire_parameter(stream,value):
    if value is None:stream.write('-99 1 0 0 0\n');return
    arr=np.asarray(value);array=isinstance(value,np.ndarray)
    # Fortran has no distinct zero-dimensional ndarray object. A length-one
    # array preserves its array validation/legacy-broadcast route.
    if array and arr.ndim==0:arr=arr.reshape(1)
    rank=arr.ndim;dims=list(arr.shape)+[1]*(3-arr.ndim)
    stream.write(f'{rank} {DTYPES[arr.dtype]} {dims[0]} {dims[1]} {dims[2]}\n')
    data=arr.ravel(order='F')
    if arr.dtype.kind in 'iub':stream.write(' '.join(str(int(v)) for v in data)+'\n')
    else:stream.write(' '.join(format(float(v.real),'.17g') for v in data)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_cosine_csr.py',ROOT/'validation/compare_paired_sparse.py',
        ROOT/'src/sklearn_public_kernels.f90',ROOT/'src/sklearn_euclidean.f90',ROOT/'src/sklearn_kernel_dispatch.f90',
        ROOT/'src/sklearn_metrics.f90',ROOT/'app/reference_public_kernels_driver.f90',a.executable,
        *[Path(mod.__file__) for mod in [pw,source_sparse]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[];arrays=0
    for ident,(x,y,storage,kind,degree,gamma,coef) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x if storage not in [2,4,5,7] else x.toarray();yy=y if storage not in [1,4] else y.toarray()
                if storage in [3,5]:yy=None
                if storage in [6,7]:yy=xx
                kw={k:v for k,v in [('degree',degree),('gamma',gamma),('coef0',coef)] if v is not None}
                z=FUNCTIONS[kind-1](xx,yy,**kw)
                emit('case',[ident]);emit('shape',z.shape);emit('kernel',z)
                for name,t in [('x',x),('y',y)]:
                    emit(name+'_ptr',t.indptr+1);emit(name+'_idx',t.indices+1);emit(name+'_data',t.data)
                for name,v in [('degree',degree),('gamma',gamma),('coef0',coef)]:emit(name,[] if v is None else v)
                arrays+=int(isinstance(gamma,np.ndarray))
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {storage} {kind}\n')
        for t in [x,y]:
            stream.write(f'{t.shape[0]} {t.shape[1]} {t.nnz}\n')
            for row in [t.indptr+1,t.indices+1,t.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        for v in [degree,gamma,coef]:wire_parameter(stream,v)
        item=(ident,stream.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    run=subprocess.run([str(a.executable)],input=str(len(accepted))+'\n'+''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert run.returncode==0,(run.stdout[-2500:],run.stderr)
    rows=iter(run.stdout.splitlines());groups=values=nonfinite=0
    for ident,_,expected in accepted:
        for name,want in expected:
            parts=next(rows).split();assert parts[0]==name,(ident,name,parts[:8])
            integer=name in ['degree','gamma','coef0'] and want.dtype.kind in 'iu'
            got=np.array(parts[1:],dtype=np.int64 if integer else float)
            if name=='kernel':
                np.testing.assert_allclose(got,want,atol=3e-12,rtol=3e-12,equal_nan=True,err_msg=str(ident))
                np.testing.assert_array_equal(np.signbit(got[want==0]),np.signbit(want[want==0]),err_msg=f'{ident}: zero signs')
                nonfinite+=int(np.count_nonzero(~np.isfinite(want)))
            else:
                np.testing.assert_array_equal(got,want,err_msg=f'{ident}: {name}')
                if name.endswith('_data') or name in ['degree','gamma','coef0']:
                    np.testing.assert_array_equal(np.signbit(got),np.signbit(want))
            groups+=1;values+=want.size
    assert next(rows,None) is None
    errors=[]
    for (ident,wire,_),kind,message in rejected:
        run=subprocess.run([str(a.executable)],input='1\n'+wire,text=True,capture_output=True)
        assert run.returncode and 'ERROR STOP' in run.stderr and not any(v in run.stderr for v in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,kind,message,run.stdout,run.stderr)
        errors.append(dict(id=ident,source_type=kind,message=message,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),gamma_array_fixtures=arrays,source_paired_rejections=errors,groups=groups,values=values,
        source_nonfinite_values=nonfinite,zero_dimensional_parameter_binding='one-element native arrays',inputs_sha256=frozen),indent=2)+'\n')
    print(f'Public RBF/poly/sigmoid: {len(accepted)} fixtures ({arrays} gamma arrays), {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
