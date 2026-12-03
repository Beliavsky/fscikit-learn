"""Public Manhattan distances with raw CSR, mixed/dense inputs and preserved state."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import scipy.sparse._sparsetools as source_sparse
import sklearn
import sklearn.metrics.pairwise as pw
import sklearn.metrics._pairwise_fast as source_fast
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    from compare_cosine_csr import fixtures as base
    from compare_laplacian_csr import fixtures as laplacian
    for x,y,storage in base():
        yield x,y,storage
        if storage==0:
            yield x.copy(),y.copy(),4
            yield x.copy(),y.copy(),5
    for x,y,storage,gamma in laplacian():
        if x.shape==(1,7) and x.nnz in [17,33,65,129]:
            yield x,y,storage
            if storage==0:
                yield x.copy(),y.copy(),4
                yield x.copy(),y.copy(),5

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_paired_sparse.py',ROOT/'validation/compare_cosine_csr.py',ROOT/'validation/compare_laplacian_csr.py',ROOT/'src/sklearn_manhattan.f90',ROOT/'src/sklearn_libsvm_sparse.f90',ROOT/'src/sklearn_metrics.f90',
        ROOT/'src/sklearn_pairwise_measures.f90',ROOT/'app/reference_manhattan_csr_driver.f90',a.executable,
        *[Path(m.__file__) for m in [pw,source_sparse,source_fast]]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[]
    for ident,(x,y,storage) in enumerate(fixtures()):
        error=None;expected=[]
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                xx=x.copy() if storage not in [2,4,5] else x.toarray()
                yy=y.copy() if storage not in [1,4] else y.toarray()
                if storage in [3,5]:yy=None
                result=pw.manhattan_distances(xx,yy)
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
    guards=[]
    # Source does not promise safe malformed-CSR access. Check native diagnostics
    # without invoking its unchecked sparse C loops on these storage violations.
    for name,shape,ptr,idx in [('zero_column',(1,3),[1,2],[0]),
            ('large_column',(1,3),[1,2],[4]),('zero_pointer',(1,3),[0,2],[1]),
            ('large_endpoint',(1,3),[1,3],[1]),('decreasing_pointer',(3,3),[1,2,1,2],[1])]:
        wire=f'1\n0 0\n{shape[0]} {shape[1]} 1\n'+ ' '.join(map(str,ptr))+'\n'+' '.join(map(str,idx))+'\n1\n1 3 0\n1 1\n\n\n'
        p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(v in p.stderr for v in ['SIGFPE','Fortran runtime error','Segmentation fault']),(name,p.stdout,p.stderr)
        guards.append(dict(name=name,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        successful_fixtures=len(accepted),source_paired_rejections=errors,native_storage_guards=guards,groups=groups,values=values,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Raw Manhattan CSR: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
