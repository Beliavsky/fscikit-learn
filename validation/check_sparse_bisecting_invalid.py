"""Paired validation and dense-to-CSR refit failures for BisectingKMeans."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import BisectingKMeans
import sklearn
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
GUARDS={'unfitted':'BisectingKMeans is not fitted','clusters':'invalid BisectingKMeans n_clusters','iterations':'invalid BisectingKMeans iteration controls','restarts':'invalid BisectingKMeans iteration controls','tol':'BisectingKMeans tolerance must be finite and nonnegative','init':'unknown BisectingKMeans initialization','algorithm':'unknown BisectingKMeans algorithm','strategy':'unknown BisectingKMeans strategy','weights':'BisectingKMeans sample weight shape mismatch','zero_weights':'KMeans random probabilities must be finite','nonfinite':'BisectingKMeans CSR data must be finite','query_width':'BisectingKMeans query feature count mismatch','query_nonfinite':'BisectingKMeans CSR data must be finite','refit_width':'BisectingKMeans stale dense-refit mean feature mismatch'}


def source_case(case):
    a=np.column_stack([np.array([-3.,-2.,-1.,1.,2.,3.]),np.zeros(6)]);x=csr_matrix(a);q=x.copy();w=np.array([1.,2.,1.,1.,1.,2.])
    options=dict(n_clusters=2,n_init=3,tol=0,random_state=0)
    if case=='unfitted':return BisectingKMeans().predict(q)
    if case=='clusters':options['n_clusters']=7
    if case=='iterations':options['max_iter']=0
    if case=='restarts':options['n_init']=0
    if case=='tol':options['tol']=-1
    if case=='init':options['init']='bad'
    if case=='algorithm':options['algorithm']='bad'
    if case=='strategy':options['bisecting_strategy']='bad'
    if case=='nonfinite':x.data[0]=np.nan
    model=BisectingKMeans(**options)
    if case=='weights':return model.fit(x,sample_weight=np.ones(1))
    if case=='zero_weights':return model.fit(x,sample_weight=np.zeros(6))
    if case=='refit_width':
        model.fit(a,sample_weight=w);wide=csr_matrix(np.column_stack([a,a[:,0]**2]));model.fit(wide,sample_weight=w);return model.predict(wide)
    model.fit(x,sample_weight=w)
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
    print(len(checks),'paired sparse BisectingKMeans rejection checks PASS',flush=True)


if __name__=='__main__':main()
