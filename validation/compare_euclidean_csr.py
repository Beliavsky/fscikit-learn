"""Public Euclidean distances: raw products, norm hints, identity and IEEE state."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.utils.sparsefuncs_fast as source_norm
from compare_cosine_csr import fixtures as base_fixtures
from compare_paired_sparse import raw
ROOT=Path(__file__).resolve().parents[1]
DTYPES={np.dtype(t):i for i,t in enumerate([np.float64,np.float32,np.int32,np.int64,np.bool_,np.complex128,np.int8,np.int16],1)}

def fixtures():
    for storage in range(8):
        x=sp.csr_matrix((2,3));y=sp.csr_matrix((3,3));m=2 if storage in [3,5,6,7] else 3
        for squared in [False,True]:
            for sx,sy in [(0.,0.),(-0.,0.),(0.,-0.),(-0.,-0.)]:
                yield x.copy(),y.copy(),storage,squared,np.full(2,sx),np.full(m,sy)
    for x,y,storage in base_fixtures():
        modes=[storage]
        if storage==0:modes+=[4]
        if storage==3:modes+=[5,6,7]
        for mode in modes:
            for squared in [False,True]:yield x.copy(),y.copy(),mode,squared,None,None
    rng=np.random.RandomState(2026);x=raw(rng,3,7,2,1.);y=raw(rng,5,7,2,1.)
    x.data=rng.normal(size=x.nnz);y.data=rng.normal(size=y.nnz)
    types=[np.float64,np.float32,np.int32,np.int64,np.bool_,np.int8,np.int16]
    for storage in range(8):
        n=x.shape[0];m=n if storage in [3,5,6,7] else y.shape[0]
        for squared in [False,True]:
            for variant in range(2):
                xx=np.arange(n)*3.+(7 if variant==0 else -9)
                yy=np.arange(m)*2.+(19 if variant==0 else -13)
                for shape in range(3):
                    for i,typ in enumerate(types):
                        nx=xx.astype(typ);ny=yy.astype(types[(i+1)%len(types)])
                        if shape==1:nx=nx[:,None];ny=ny[None,:]
                        if shape==2:nx=nx[None,:];ny=ny[:,None]
                        for mask in [1,2,3]:yield x.copy(),y.copy(),storage,squared,nx if mask&1 else None,ny if mask&2 else None
        for side in [0,1]:
            count=n if side==0 else m
            invalid=[np.array(1.),np.zeros(0),np.zeros(count+1),np.ones((2,2)),np.ones((count,1,1)),
                np.full(count,np.nan),np.full((count,1),np.inf),np.full(count,np.nan,np.float32),
                np.ones(count,np.complex128)]
            for hint in invalid:
                yield x.copy(),y.copy(),storage,True,hint if side==0 else None,hint if side==1 else None

def wire_hint(stream,h):
    if h is None:stream.write('0 1 0 0\n');return
    rank=h.ndim;dtype=DTYPES[h.dtype];n=h.shape[0] if rank else 1;m=h.shape[1] if rank>1 else 1
    stream.write(f'{rank if rank else -1} {dtype} {n} {m}\n')
    stream.write(' '.join(format(float(v.real),'.17g') for v in h.ravel(order='F'))+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_cosine_csr.py',ROOT/'validation/compare_paired_sparse.py',
        ROOT/'src/sklearn_euclidean.f90',ROOT/'src/sklearn_kernel_dispatch.f90',ROOT/'src/sklearn_metrics.f90',
        ROOT/'app/reference_euclidean_csr_driver.f90',a.executable,*[Path(m.__file__) for m in [pw,source_sparse,source_norm]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[]
    for ident,(x,y,storage,squared,nx,ny) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x if storage not in [2,4,5,7] else x.toarray()
                yy=y if storage not in [1,4] else y.toarray()
                if storage in [3,5]:yy=None
                if storage in [6,7]:yy=xx
                result=pw.euclidean_distances(xx,yy,squared=squared,X_norm_squared=nx,Y_norm_squared=ny)
                emit('case',[ident]);emit('shape',result.shape);emit('distance',result)
                for name,z in [('x',x),('y',y)]:
                    emit(name+'_ptr',z.indptr+1);emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
                emit('hint_x',np.array([]) if nx is None else nx);emit('hint_y',np.array([]) if ny is None else ny)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {storage} {int(squared)}\n')
        for z in [x,y]:
            stream.write(f'{z.shape[0]} {z.shape[1]} {z.nnz}\n')
            for row in [z.indptr+1,z.indices+1,z.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        wire_hint(stream,nx);wire_hint(stream,ny);item=(ident,stream.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    p=subprocess.run([str(a.executable)],input=str(len(accepted))+'\n'+''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert p.returncode==0,(p.stdout[-2500:],p.stderr)
    rows=iter(p.stdout.splitlines());groups=values=nonfinite=0
    for ident,_,expected in accepted:
        for name,want in expected:
            parts=next(rows).split();assert parts[0]==name,(ident,name,parts[:8])
            got=np.array(parts[1:],float)
            if name=='distance':
                np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12,equal_nan=True,err_msg=str(ident))
                np.testing.assert_array_equal(np.signbit(got[want==0]),np.signbit(want[want==0]),err_msg=f'{ident}: zero signs')
                nonfinite+=int(np.count_nonzero(~np.isfinite(want)))
            else:
                np.testing.assert_array_equal(got,want,err_msg=f'{ident}: {name}')
                if name.endswith('_data') or name.startswith('hint_'):np.testing.assert_array_equal(np.signbit(got),np.signbit(want))
            groups+=1;values+=want.size
    assert next(rows,None) is None
    errors=[]
    for (ident,wire,_),kind,message in rejected:
        p=subprocess.run([str(a.executable)],input='1\n'+wire,text=True,capture_output=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(v in p.stderr for v in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,kind,message,p.stdout,p.stderr)
        errors.append(dict(id=ident,source_type=kind,message=message,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),source_paired_rejections=errors,groups=groups,values=values,
        source_nonfinite_values=nonfinite,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Raw Euclidean CSR: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
