"""Raw CSR paired distances, normalization order, mixed inputs and quiet IEEE states."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import numpy._core._multiarray_umath as source_numpy
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import scipy.sparse._compressed as source_compressed
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.preprocessing._data as source_normalize
import sklearn.utils.sparsefuncs_fast as source_norm
ROOT=Path(__file__).resolve().parents[1]
FUNCTIONS=[pw.paired_euclidean_distances,pw.paired_manhattan_distances,pw.paired_cosine_distances]

def raw(rng,n,p,layout,scale):
    ptr=[0];idx=[];data=[]
    for i in range(n):
        columns=np.arange(p) if layout==0 else rng.permutation(p)
        for j in columns:
            if rng.rand()>.3:continue
            for _ in range(1+int(layout==2 and rng.rand()<.6)):
                idx.append(j);data.append(float(rng.choice([-1.,0.,1.]))*scale)
        ptr.append(len(idx))
    return sp.csr_matrix((np.array(data,float),idx,ptr),shape=(n,p))

def fixtures():
    for seed in [0,42,2026]:
        rng=np.random.RandomState(seed)
        for n,p in [(1,1),(3,7),(7,31),(3,129)]:
            for layout in range(3):
                for scale in [1.,1e-16,1e-160,1e-200,1e200,1e308]:
                    x=raw(rng,n,p,layout,scale);y=raw(rng,n,p,(layout+1)%3,scale)
                    for kind in range(3):
                        for storage in range(3):yield x.copy(),y.copy(),kind,storage
    # Identical inputs with duplicate overflow differ from algebraic dense zero.
    for data in [[1e308,1e308],[-1e308,1e308],[1.,-1.],[-0.,0.],[1e-160,1e-160]]:
        x=sp.csr_matrix((np.array(data),[1,1],[0,2]),shape=(1,3))
        for kind in range(3):
            for storage in range(3):yield x.copy(),x.copy(),kind,storage
    for p in [127,129,8193]:
        rng=np.random.RandomState(p);x=sp.csr_matrix(rng.normal(size=(1,p)));y=sp.csr_matrix(rng.normal(size=(1,p)))
        for kind in range(3):
            for storage in range(3):yield x.copy(),y.copy(),kind,storage
    for n,p in [(0,3),(2,0)]:
        for kind in range(3):
            for storage in range(3):yield sp.csr_matrix((n,p)),sp.csr_matrix((n,p)),kind,storage
    for value in [np.nan,np.inf,-np.inf]:
        x=sp.csr_matrix(([value],[1],[0,1]),shape=(1,3));y=sp.csr_matrix((1,3))
        for kind in range(3):
            for storage in range(3):yield x.copy(),y.copy(),kind,storage
    for kind in range(3):
        for storage in range(3):
            yield sp.csr_matrix((2,3)),sp.csr_matrix((2,4)),kind,storage
            yield sp.csr_matrix((2,3)),sp.csr_matrix((3,3)),kind,storage

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'src/sklearn_paired_sparse.f90',ROOT/'src/sklearn_pairwise_measures.f90',
        ROOT/'src/sklearn_ieee_math.f90',ROOT/'src/sklearn_sparse.f90',ROOT/'app/reference_paired_sparse_driver.f90',a.executable,
        *[Path(m.__file__) for m in [source_numpy,source_sparse,source_compressed,pw,source_normalize,source_norm]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[]
    for ident,(x,y,kind,storage) in enumerate(fixtures()):
        if a.quick and ident%27!=0 and ident<1944:continue
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel().copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x if storage!=2 else x.toarray();yy=y if storage!=1 else y.toarray()
                distance=FUNCTIONS[kind](xx,yy)
                emit('case',[ident]);emit('distance',distance)
                for name,z in [('x',x),('y',y)]:
                    emit(name+'_ptr',z.indptr+1);emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {kind+1} {storage}\n')
        for z in [x,y]:
            stream.write(f'{z.shape[0]} {z.shape[1]} {z.nnz}\n')
            for row in [z.indptr+1,z.indices+1,z.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        item=(ident,stream.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    p=subprocess.run([str(a.executable)],input=str(len(accepted))+'\n'+''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert p.returncode==0,(p.stdout[-2200:],p.stderr)
    rows=iter(p.stdout.splitlines());groups=values=nonfinite=0
    for ident,_,expected in accepted:
        for name,want in expected:
            fields=next(rows).split();assert fields[0]==name,(ident,name,fields[:8])
            got=np.array(fields[1:],float)
            if name=='distance':
                np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12,equal_nan=True,err_msg=f'{ident}: {name}')
                nonfinite+=int(np.count_nonzero(~np.isfinite(want)))
            else:
                np.testing.assert_array_equal(got,want,err_msg=f'{ident}: {name}')
                if name.endswith('_data'):np.testing.assert_array_equal(np.signbit(got),np.signbit(want))
            groups+=1;values+=want.size
    assert next(rows,None) is None
    errors=[]
    for (ident,wire,_),kind,message in rejected:
        p=subprocess.run([str(a.executable)],input='1\n'+wire,text=True,capture_output=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(v in p.stderr for v in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,kind,message,p.stdout,p.stderr)
        errors.append(dict(id=ident,source_type=kind,message=message,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,quick=a.quick,sklearn=sklearn.__version__,numpy=np.__version__,
        scipy=scipy.__version__,successful_fixtures=len(accepted),source_paired_rejections=errors,groups=groups,values=values,
        source_nonfinite_values=nonfinite,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Raw paired CSR: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
