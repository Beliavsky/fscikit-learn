"""LabelBinarizer dense indicator fits, CSR encodings and indicator inverse contracts."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import LabelBinarizer
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    rng=np.random.default_rng(62102)
    for seed in range(3):
        for n,p in [(1,2),(7,2),(13,3),(9,7),(6,1)]:
            for values in [[0,1],[-2,3],[2,3],[-1,0],[0],[3],[0,1,2]]:
                train=rng.choice(values,(n,p));m=5
                for neg,pos in [(0,1),(-3,5),(-2,0),(2,7),(0,5)]:
                    for sparse in [False,True]:
                        variant=(seed+p+neg)%4
                        query=(rng.choice(values,(m,p)) if variant==0 else
                               rng.integers(-1,p+2,m) if variant==1 else
                               rng.choice([0,1],(m,p+1)) if variant==2 else
                               rng.choice(values,(m,1)))
                        width=p if p>1 else 1
                        scores=rng.choice([-2.,-.5,0.,.5,2.,5.],(m,width))
                        cut=[None,0.,-.5][seed]
                        yield train,query,neg,pos,sparse,scores,cut,bool(seed%2) and p>1
    # IEEE thresholding and score behavior (the source performs no finiteness check).
    train=np.array([[0,1,0],[1,0,1]])
    for cut in [None,-np.inf,-1.,0.,.5,np.inf,np.nan]:
        for sparse_scores in [False,True]:
            scores=np.array([[np.nan,np.inf,-np.inf],[0.,-.5,.5]])
            yield train,train,0,1,False,scores,cut,sparse_scores

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),ROOT/'src/sklearn_label_binarization.f90',ROOT/'src/sklearn_label_binarize.f90',
           ROOT/'app/reference_label_indicator_driver.f90',a.executable,
           Path(sklearn.__file__).parent/'preprocessing/_label.py']
    frozen={str(p):sha(p) for p in files};passed=[];rejected=[];groups=values=0
    for ident,(train,query,neg,pos,sparse,scores,cut,sparse_scores) in enumerate(fixtures()):
        expected={};error=None
        def emit(name,z):expected[name]=np.asarray(z).ravel(order='F')
        def emit_sparse(name,z):
            z=sp.csr_matrix(z);emit(name+'_shape',z.shape);emit(name+'_ptr',z.indptr+1)
            emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                model=LabelBinarizer(neg_label=neg,pos_label=pos).fit(train)
                emit('classes',model.classes_);emit('type',[model.y_type_=='multilabel-indicator'])
                model.sparse_output=sparse
                fitted=model.fit_transform(train);encoded=model.transform(query)
                if sparse:emit_sparse('fit',fitted);emit_sparse('query',encoded)
                else:emit('fit',fitted);emit('query',encoded)
                emit('shape',encoded.shape)
                decoded=model.inverse_transform(sp.csr_matrix(scores) if sparse_scores else scores,threshold=cut)
                emit('inverse',decoded)
                if model.y_type_=='multilabel-indicator':
                    emit_sparse('inverse_csr',decoded)
                    decoded=model.inverse_transform(train)
                    emit('integer_inverse',decoded);emit_sparse('integer_csr',decoded)
                emit('owned_classes',model.classes_)
                model.fit([9,7,9]);emit('refit_classes',model.classes_)
            except (ValueError,IndexError,TypeError) as e:error=e
        stream=io.StringIO();n,p=train.shape;m=len(query);q=0 if query.ndim==1 else query.shape[1]
        stream.write(f'{n} {p} {m} {q} {neg} {pos} {int(sparse)} {scores.shape[1]} {int(cut is not None)} {cut if cut is not None else 0} {int(sparse_scores)}\n')
        np.savetxt(stream,train,fmt='%d');np.savetxt(stream,query.reshape(m,-1),fmt='%d');np.savetxt(stream,scores)
        run=subprocess.run([str(a.executable)],input=stream.getvalue(),text=True,capture_output=True)
        if error is not None:
            assert run.returncode and 'ERROR STOP' in run.stderr and not any(s in run.stderr for s in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,str(error),run.stdout,run.stderr)
            rejected.append(dict(id=ident,source_type=type(error).__name__,message=str(error),passed=True));continue
        assert run.returncode==0,(ident,run.stdout,run.stderr)
        actual={line.split()[0]:np.array(line.split()[1:],dtype=np.int64) for line in run.stdout.splitlines() if line.strip()}
        assert actual.keys()==expected.keys(),(ident,actual.keys(),expected.keys())
        for key,want in expected.items():
            np.testing.assert_array_equal(actual[key],want,err_msg=f'fixture {ident}: {key}')
            groups+=1;values+=want.size
        passed.append(ident)
    assert frozen=={str(p):sha(p) for p in files}
    a.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,
        successful_fixtures=len(passed),source_paired_rejections=rejected,groups=groups,values=values,
        inputs_sha256=frozen),indent=2)+'\n')
    print(f'LabelBinarizer indicators: {len(passed)} fixtures, {len(rejected)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
