"""Paired sklearn label diffusion validation failures for the typed CSR interface."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.semi_supervised import LabelPropagation,LabelSpreading
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
GUARDS={'unfitted':'label diffusion model is not fitted','neighbors':'semi-supervised n_neighbors must be positive','kernel':'unknown semi-supervised kernel','gamma':'invalid label diffusion controls','tol':'invalid label diffusion controls','iterations':'invalid label diffusion controls','labels':'semi-supervised fit requires at least one labeled sample','nonfinite':'label diffusion CSR data must be finite','alpha':'LabelSpreading alpha must lie in (0,1)','query_width':'label diffusion feature count mismatch','query_nonfinite':'label diffusion CSR data must be finite'}


def source_case(case):
    x=csr_matrix(np.column_stack([np.array([0.,1.,2.,10.,11.,12.]),np.zeros(6)]));q=x[[1,3]].copy();y=np.array([-7,-1,-1,11,-1,-1])
    if case=='unfitted':return LabelPropagation().predict_proba(q)
    options={}
    if case=='neighbors':options['n_neighbors']=0
    if case=='kernel':options['kernel']='bad'
    if case=='gamma':options['gamma']=-1
    if case=='tol':options['tol']=-1
    if case=='iterations':options['max_iter']=0
    if case=='labels':y[:]=-1
    if case=='nonfinite':x.data[0]=np.nan
    if case=='alpha':return LabelSpreading(alpha=1).fit(x,y)
    model=LabelPropagation(**options).fit(x,y)
    if case=='query_width':return model.predict_proba(csr_matrix((2,3)))
    if case=='query_nonfinite':q.data[0]=np.nan;return model.predict_proba(q)
    return model


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case,diagnostic in GUARDS.items():
            error=None
            try:source_case(case)
            except (ValueError,AttributeError) as e:error=type(e).__name__+': '+str(e)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True);output=run.stdout+run.stderr
            assert run.returncode and diagnostic in output,(case,output)
            assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,output)
            checks.append(dict(case=case,source_error=error,diagnostic=diagnostic,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(checks),'paired label diffusion rejections PASS',flush=True)


if __name__=='__main__':main()
