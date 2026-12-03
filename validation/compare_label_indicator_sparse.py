"""CSR LabelBinarizer fitting/queries, raw storage, inverse and fitted-format state."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
from sklearn.preprocessing import LabelBinarizer
from compare_label_binarize_sparse import fixtures as functional_fixtures
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    matrices={}
    for mid,y,*_ in functional_fixtures():matrices.setdefault(mid,y)
    for mid,y in matrices.items():
        p=y.shape[1]
        for negative,positive in [(0,1),(0,3),(-2,0),(-3,5)]:
            for sparse in [False,True]:
                for variant in range(3):
                    query=(y.copy() if variant==0 else sp.csr_matrix((2,p)) if variant==1 else
                           sp.csr_matrix((np.array([0.,1.,1.,0.]),[0,max(p-1,0),0,max(p-1,0)],[0,2,4]),shape=(2,max(p,1))))
                    yield 2,2,y.copy(),query,negative,positive,sparse,[None,0.,-.5][variant]
    # Dense/vector fits with CSR queries and CSR fits with dense/vector queries.
    for p in [2,3,5]:
        y=sp.csr_matrix(np.resize([0,1,1,0,0],(5,p)))
        for fk,qk in [(1,2),(2,1),(2,0)]:
            query=sp.csr_matrix(np.resize([0,1,0,0,1],(4,p if qk!=0 else 1)))
            for negative,positive in [(0,1),(0,4),(-2,0),(-3,5)]:
                for sparse in [False,True]:yield fk,qk,y.copy(),query.copy(),negative,positive,sparse,None
    for labels in [[7],[0,1],[0,1,2]]:
        train=sp.csr_matrix(np.array(labels)[:,None])
        for query in [sp.csr_matrix(np.eye(3)),sp.csr_matrix((3,1)),sp.csr_matrix([[0],[1],[0]])]:
            for sparse in [False,True]:yield 0,2,train.copy(),query.copy(),0,1,sparse,None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_label_binarize_sparse.py',ROOT/'src/sklearn_label_binarization.f90',
           ROOT/'src/sklearn_label_binarize.f90',ROOT/'app/reference_label_indicator_sparse_driver.f90',a.executable,
           *[Path(sklearn.__file__).parent/p for p in ['preprocessing/_label.py','utils/multiclass.py']]]
    frozen={str(p):sha(p) for p in paths};passed=[];rejected=[];groups=values=0
    for ident,(fk,qk,train,query,neg,pos,sparse,cut) in enumerate(fixtures()):
        if a.quick and ident%24 not in [0,1]:continue
        expected={};error=None
        def emit(name,z):expected[name]=np.asarray(z).ravel(order='F').copy()
        def emit_csr(name,z):
            z=sp.csr_matrix(z);emit(name+'_shape',z.shape);emit(name+'_ptr',z.indptr+1)
            emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
        # Sparse inverse thresholding mutates score pointers, which may alias
        # label_binarize's original CSR input. Keep wire fixtures independent.
        def target(y,kind):return y.copy() if kind==2 else y.toarray() if kind==1 else y.toarray()[:,0]
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                source=LabelBinarizer(neg_label=neg,pos_label=pos).fit(target(train,fk))
                emit('classes',source.classes_);emit('sparse_input',[source.sparse_input_])
                emit('type',[source.y_type_=='multilabel-indicator'])
                source.sparse_output=sparse
                fitted=source.fit_transform(target(train,fk));encoded=source.transform(target(query,qk))
                if sparse:emit_csr('fit',fitted);emit_csr('query',encoded)
                else:emit('fit',fitted);emit('query',encoded);emit('query_shape',encoded.shape)
                if source.y_type_=='multilabel-indicator':
                    decoded=source.inverse_transform(encoded,threshold=cut)
                    if source.sparse_input_:emit_csr('inverse',decoded)
                    else:emit('inverse',decoded);emit('inverse_shape',decoded.shape)
                emit('owned_sparse',[source.sparse_input_]);source.fit([7,9,7]);emit('refit_sparse',[source.sparse_input_])
                emit_csr('input',train);emit_csr('input_query',query)
            except (ValueError,TypeError,IndexError) as e:error=e
        stream=io.StringIO();stream.write(f'{fk} {qk} {neg} {pos} {int(sparse)} {int(cut is not None)} {cut if cut is not None else 0}\n')
        for y in [train,query]:
            stream.write(f'{y.shape[0]} {y.shape[1]} {y.nnz}\n')
            for row in [y.indptr+1,y.indices+1,y.data]:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        run=subprocess.run([str(a.executable)],input=stream.getvalue(),text=True,capture_output=True)
        if error is not None:
            assert run.returncode and 'ERROR STOP' in run.stderr and not any(s in run.stderr for s in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,str(error),run.stdout,run.stderr)
            rejected.append(dict(id=ident,source_type=type(error).__name__,message=str(error),passed=True));continue
        assert run.returncode==0,(ident,run.stdout,run.stderr)
        actual={line.split()[0]:line.split()[1:] for line in run.stdout.splitlines() if line.strip()}
        assert actual.keys()==expected.keys(),(ident,actual.keys(),expected.keys())
        for key,want in expected.items():
            got=np.array(actual[key],dtype=float if key.endswith('_data') else np.int64)
            np.testing.assert_array_equal(got,want,err_msg=f'fixture {ident}: {key}')
            if key.endswith('_data'):np.testing.assert_array_equal(np.signbit(got),np.signbit(want))
            groups+=1;values+=want.size
        passed.append(ident)
        if ident%240==0:print(ident,'CSR estimator configurations checked',flush=True)
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,quick=a.quick,sklearn=sklearn.__version__,numpy=np.__version__,
        scipy=scipy.__version__,successful_fixtures=len(passed),source_paired_rejections=rejected,groups=groups,values=values,
        inputs_sha256=frozen),indent=2)+'\n')
    print(f'CSR LabelBinarizer: {len(passed)} fixtures, {len(rejected)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
