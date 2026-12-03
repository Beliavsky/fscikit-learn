"""Linear/cosine public functions, including native typed CSR return adapters."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.utils.sparsefuncs_fast as source_norm
from compare_cosine_csr import fixtures as base_fixtures
from compare_laplacian_csr import fixtures as laplacian_fixtures
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    def emit(x,y,storage):
        modes=[storage]
        if storage==0:modes+=[4]
        if storage==3:modes+=[5,6,7]
        for mode in modes:
            for metric in [1,2]:
                for dense in [False,True]:yield x.copy(),y.copy(),mode,metric,dense
    for x,y,storage in base_fixtures():yield from emit(x,y,storage)
    for x,y,storage,_ in laplacian_fixtures():
        if x.shape==(1,7) and x.nnz in [17,33,65,129]:yield from emit(x,y,storage)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_cosine_csr.py',ROOT/'validation/compare_paired_sparse.py',
        ROOT/'validation/compare_laplacian_csr.py',ROOT/'src/sklearn_pairwise_products.f90',
        ROOT/'src/sklearn_kernel_dispatch.f90',ROOT/'src/sklearn_metrics.f90',
        ROOT/'app/reference_pairwise_products_csr_driver.f90',a.executable,*[Path(m.__file__) for m in [pw,source_sparse,source_norm]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[];sparse_cases=0
    for ident,(x,y,storage,metric,dense) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x if storage not in [2,4,5,7] else x.toarray()
                yy=y if storage not in [1,4] else y.toarray()
                if storage in [3,5]:yy=None
                if storage in [6,7]:yy=xx
                f=pw.linear_kernel if metric==1 else pw.cosine_similarity
                result=f(xx,yy,dense_output=dense);sparse=sp.issparse(result)
                emit('case',[ident]);emit('format',[int(sparse)]);emit('shape',result.shape)
                if sparse:
                    sparse_cases+=1;emit('ptr',result.indptr+1);emit('idx',result.indices+1);emit('data',result.data)
                else:emit('dense',result)
                for name,z in [('x',x),('y',y)]:
                    emit(name+'_ptr',z.indptr+1);emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {storage} {metric} {int(dense)}\n')
        for z in [x,y]:
            stream.write(f'{z.shape[0]} {z.shape[1]} {z.nnz}\n')
            for row in [z.indptr+1,z.indices+1,z.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        item=(ident,stream.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    p=subprocess.run([str(a.executable)],input=str(len(accepted))+'\n'+''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert p.returncode==0,(p.stdout[-2500:],p.stderr)
    rows=iter(p.stdout.splitlines());groups=values=nonfinite=0
    for ident,_,expected in accepted:
        for name,want in expected:
            parts=next(rows).split();assert parts[0]==name,(ident,name,parts[:8])
            got=np.array(parts[1:],float)
            if name in ['dense','data']:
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
    guards=[]
    for metric in [1,2]:
        wire=f'1\n0 0 {metric} -1\n1 1 1\n1 2\n1\n1\n1 1 1\n1 2\n1\n1\n'
        p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
        message=p.stdout+p.stderr
        assert p.returncode and 'ERROR STOP' in p.stderr and 'use ' in message and '_csr for sparse output' in message,(metric,p.stdout,p.stderr)
        guards.append(dict(metric=metric,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),sparse_output_fixtures=sparse_cases,source_paired_rejections=errors,typed_return_guards=guards,
        groups=groups,values=values,source_nonfinite_values=nonfinite,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Public linear/cosine: {len(accepted)} fixtures ({sparse_cases} CSR), {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
