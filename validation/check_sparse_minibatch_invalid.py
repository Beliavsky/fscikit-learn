"""Pair sparse MiniBatchKMeans diagnostics with installed sklearn failures."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
import sklearn
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
GUARDS={'unfitted':'MiniBatchKMeans is not fitted','neighbors':'invalid MiniBatchKMeans n_clusters','batch':'invalid MiniBatchKMeans iteration or batch size','iterations':'invalid MiniBatchKMeans iteration or batch size','tol':'MiniBatchKMeans tolerance must be finite and nonnegative','ratio':'MiniBatchKMeans reassignment ratio must be finite and nonnegative','weights':'MiniBatchKMeans sample weight shape mismatch','nonfinite':'MiniBatchKMeans CSR data must be finite','initial_shape':'MiniBatchKMeans initial center shape mismatch','query_width':'MiniBatchKMeans query feature count mismatch','query_nonfinite':'MiniBatchKMeans CSR data must be finite','fit_predict_labels':'MiniBatchKMeans fit_predict requires compute_labels'}


def source_case(case):
    a=np.column_stack([np.array([0.,1.,2.,8.,9.,10.]),np.array([0.,1.,0.,0.,1.,0.])]);x=csr_matrix(a);q=x.copy()
    options=dict(n_clusters=2,n_init=1,max_iter=2,batch_size=3,init=a[[0,3]],reassignment_ratio=0,max_no_improvement=None)
    if case=='unfitted':return MiniBatchKMeans().predict(q)
    if case=='neighbors':options['n_clusters']=7
    if case=='batch':options['batch_size']=0
    if case=='iterations':options['max_iter']=0
    if case=='tol':options['tol']=-1
    if case=='ratio':options['reassignment_ratio']=-1
    if case=='nonfinite':x.data[0]=np.nan
    if case=='initial_shape':options['init']=np.zeros((1,2))
    model=MiniBatchKMeans(**options)
    if case=='fit_predict_labels':model.set_params(compute_labels=False);return model.fit_predict(x)
    if case=='weights':return model.fit(x,sample_weight=np.ones(1))
    model.fit(x)
    if case=='query_width':return model.predict(csr_matrix((6,3)))
    if case=='query_nonfinite':q.data[0]=np.nan;return model.predict(q)
    return model


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case,message in GUARDS.items():
            error=None
            try:source_case(case)
            except (ValueError,AttributeError) as e:error=type(e).__name__+': '+str(e)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True);output=run.stdout+run.stderr
            assert run.returncode and message in output,(case,output)
            assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,output)
            checks.append(dict(case=case,source_error=error,diagnostic=message,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(checks),'paired sparse MiniBatchKMeans rejection checks PASS',flush=True)


if __name__=='__main__':main()
