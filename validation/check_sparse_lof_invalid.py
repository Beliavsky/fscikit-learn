"""Pair LOF typed-adapter diagnostics with sklearn 1.6.1 exceptions."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import LocalOutlierFactor
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
GUARDS={'unfitted':'local_outlier_factor is not fitted','one_sample':'LOF requires at least two samples','neighbors':'n_neighbors must be positive','contamination':'LOF contamination must be -1','nan_contamination':'LOF contamination must be finite','metric':'unsupported sparse neighbor metric','sparse_power':'unsupported sparse neighbor metric','nonfinite':'neighbor sparse X contains NaN','precomputed_shape':'precomputed neighbor fit must be square','precomputed_negative':'precomputed neighbor distances must be nonnegative','novelty':'LOF query scoring requires novelty=true','fit_predict_novelty':'LOF fit_predict requires novelty=false','query_width':'neighbor query feature count mismatch','query_nonfinite':'neighbor sparse X contains NaN','tree_sparse_query':'tree neighbor queries require dense input','precomputed_edges':'precomputed neighbor row has insufficient stored edges'}


def source_case(case):
    a=np.column_stack([np.array([0,.1,.2,.3,.4,10]),np.array([0,.1,.2,.3,.4,10])*2])
    x=csr_matrix(a);q=csr_matrix([[0.,0.],[20.,20.]])
    options=dict(n_neighbors=2,algorithm='brute')
    if case=='unfitted':return LocalOutlierFactor(novelty=True).score_samples(q)
    if case=='one_sample':return LocalOutlierFactor(**options).fit(a[:1])
    if case=='neighbors':options['n_neighbors']=0
    if case=='contamination':options['contamination']=.6
    if case=='nan_contamination':options['contamination']=np.nan
    if case=='metric':options['metric']='bad'
    if case=='sparse_power':options['p']=3
    if case=='nonfinite':x.data[0]=np.nan
    if case=='precomputed_shape':options['metric']='precomputed'
    if case=='precomputed_negative':x=csr_matrix(-np.tile(a[:,0,None],(1,6)));options['metric']='precomputed'
    if case=='fit_predict_novelty':return LocalOutlierFactor(novelty=True,**options).fit_predict(x)
    if case=='precomputed_edges':return LocalOutlierFactor(metric='precomputed',**options).fit(csr_matrix((np.zeros(6),(np.arange(6),np.arange(6))),shape=(6,6)))
    if case=='tree_sparse_query':return LocalOutlierFactor(novelty=True,n_neighbors=2,algorithm='kd_tree').fit(a).score_samples(q)
    if case in ['novelty','query_width','query_nonfinite']:
        model=LocalOutlierFactor(novelty=case!='novelty',**options).fit(x)
        if case=='query_width':q=csr_matrix((2,3))
        if case=='query_nonfinite':q.data[0]=np.nan
        return model.score_samples(q)
    return LocalOutlierFactor(**options).fit(x)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case,diagnostic in GUARDS.items():
            error=None
            try:source_case(case)
            except (ValueError,AttributeError) as exc:error=type(exc).__name__+': '+str(exc)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True)
            output=run.stdout+run.stderr
            assert run.returncode and diagnostic in output,(case,output)
            assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']), (case,output)
            checks.append(dict(case=case,diagnostic=diagnostic,source_error=error,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(checks),'paired LOF rejection checks PASS',flush=True)


if __name__=='__main__':main()
