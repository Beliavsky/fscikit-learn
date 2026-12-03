"""Raw CSR Laplacian kernels against sklearn 1.6.1, including owned-state adaptation."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.metrics._pairwise_fast as source_fast
from compare_cosine_csr import fixtures as cosine_fixtures
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for x,y,storage in cosine_fixtures():
        for gamma in [None,.125,3.]:yield x.copy(),y.copy(),storage,gamma
    # std::sort tie order changes cancellation on long, unordered rows.
    for seed in [0,7,42]:
        rng=np.random.RandomState(seed)
        for n in [17,33,65,129]:
            idx=rng.randint(0,7,size=n)
            data=rng.choice([1e16,-1e16,1.,-1.,0.],size=n)
            x=sp.csr_matrix((data,idx,[0,n]),shape=(1,7))
            y=sp.csr_matrix(np.ones((3,7)))
            for storage in range(4):yield x.copy(),y.copy(),storage,.125

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_cosine_csr.py',ROOT/'validation/compare_paired_sparse.py',
        ROOT/'src/sklearn_libsvm_sparse.f90',ROOT/'src/sklearn_kernel_dispatch.f90',
        ROOT/'src/sklearn_pairwise_measures.f90',ROOT/'app/reference_laplacian_csr_driver.f90',a.executable,
        *[Path(m.__file__) for m in [pw,source_sparse,source_fast]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[];mutations=0
    for ident,(x,y,storage,gamma) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x.copy() if storage!=2 else x.toarray();yy=y.copy() if storage!=1 else y.toarray()
                if storage==3:yy=None
                result=pw.laplacian_kernel(xx,yy,gamma=gamma)
                if sp.issparse(xx):mutations+=int(not (np.array_equal(xx.indices,x.indices) and np.array_equal(xx.data,x.data)))
                # Dispatch gets independent raw copies, avoiding a second validation
                # of already-coalesced nonfinite data from the preceding call.
                xx=x.copy() if storage!=2 else x.toarray();yy=y.copy() if storage!=1 else y.toarray()
                if storage==3:yy=None
                dispatched=pw.pairwise_kernels(xx,yy,metric='laplacian',gamma=gamma)
                emit('case',[ident]);emit('shape',result.shape);emit('kernel',result);emit('dispatch',dispatched)
                # Native immutable-input contract, explicitly distinct from source mutation.
                for name,z in [('x',x),('y',y)]:
                    emit(name+'_ptr',z.indptr+1);emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{ident} {storage} {int(gamma is not None)} {gamma or 1.}\n')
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
            if name in ['kernel','dispatch']:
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
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),source_paired_rejections=errors,groups=groups,values=values,source_nonfinite_values=nonfinite,
        source_input_mutations=mutations,native_input_contract='owned canonical copies; caller storage preserved',inputs_sha256=frozen),indent=2)+'\n')
    print(f'Raw Laplacian CSR: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
