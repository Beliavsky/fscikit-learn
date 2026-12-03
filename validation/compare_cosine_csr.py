"""Raw sparse cosine distances and exact stored-entry normalization/product routes."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.utils.sparsefuncs_fast as source_norm
from compare_paired_sparse import fixtures as paired_fixtures,raw
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for x,y,kind,storage in paired_fixtures():
        if kind==0:yield x,y,storage
    for seed in [7,2026]:
        rng=np.random.RandomState(seed)
        for n,m,p in [(1,3,2),(7,5,17),(3,7,129)]:
            for layout in range(3):
                for scale in [1.,1e-16,1e-160,1e200,1e308]:
                    x=raw(rng,n,p,layout,scale);y=raw(rng,m,p,(layout+1)%3,scale)
                    if scale==1:
                        x.data=rng.normal(size=x.nnz);y.data=rng.normal(size=y.nnz)
                    for storage in range(4):yield x.copy(),y.copy(),storage

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_paired_sparse.py',ROOT/'src/sklearn_kernel_dispatch.f90',
        ROOT/'src/sklearn_pairwise_measures.f90',ROOT/'app/reference_cosine_csr_driver.f90',a.executable,
        *[Path(m.__file__) for m in [pw,source_sparse,source_norm]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[]
    for ident,(x,y,storage) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                result=(pw.cosine_distances(x,y) if storage==0 else pw.cosine_distances(x,y.toarray()) if storage==1
                    else pw.cosine_distances(x.toarray(),y) if storage==2 else pw.cosine_distances(x))
                emit('case',[ident]);emit('shape',result.shape);emit('distance',result)
                for name,z in [('x',x),('y',y)]:
                    emit(name+'_ptr',z.indptr+1);emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {storage}\n')
        for z in [x,y]:
            stream.write(f'{z.shape[0]} {z.shape[1]} {z.nnz}\n')
            for row in [z.indptr+1,z.indices+1,z.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        item=(ident,stream.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    p=subprocess.run([str(a.executable)],input=str(len(accepted))+'\n'+''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert p.returncode==0,(p.stdout[-2500:],p.stderr)
    rows=iter(p.stdout.splitlines());groups=values=0
    for ident,_,expected in accepted:
        for name,want in expected:
            parts=next(rows).split();assert parts[0]==name,(ident,name,parts[:8])
            got=np.array(parts[1:],float)
            if name=='distance':np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12,equal_nan=True,err_msg=str(ident))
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
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),source_paired_rejections=errors,groups=groups,values=values,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Raw cosine CSR: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
