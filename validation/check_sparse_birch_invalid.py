"""Paired CSR Birch invalid inputs and the documented native fixed-tree-controls subset."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,sklearn
from sklearn.cluster import Birch
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
GUARDS={'unfitted':'BIRCH is not fitted','unfitted_global':'BIRCH is not fitted','threshold':'BIRCH threshold must be positive','branching':'BIRCH branching_factor must be at least two','clusters':'BIRCH n_clusters must be nonnegative','nonfinite':'BIRCH CSR data must be finite','empty':'BIRCH CSR data must be nonempty','query_width':'BIRCH feature count mismatch','partial_width':'BIRCH feature count mismatch','query_nonfinite':'BIRCH CSR data must be finite','fit_predict_labels':'BIRCH fit_predict requires compute_labels','changed_controls':'BIRCH tree controls changed: call fit to reset'}
def source(case):
    a=np.column_stack([[0,.1,.2,.3,5,5.1,5.2,5.3],np.zeros(8)]);x=csr_matrix(a);q=x.copy();options=dict(threshold=.2,branching_factor=2,n_clusters=None)
    if case=='unfitted':return Birch().predict(q)
    if case=='unfitted_global':return Birch().partial_fit()
    if case=='threshold':options['threshold']=0
    if case=='branching':options['branching_factor']=1
    if case=='clusters':options['n_clusters']=-1
    if case=='nonfinite':x.data[0]=np.nan
    if case=='empty':x=csr_matrix((0,2))
    if case=='fit_predict_labels':options['compute_labels']=False;return Birch(**options).fit_predict(x)
    model=Birch(**options).fit(x)
    if case=='query_width':return model.predict(csr_matrix((8,3)))
    if case=='partial_width':return model.partial_fit(csr_matrix((8,3)))
    if case=='query_nonfinite':q.data[0]=np.nan;return model.transform(q)
    if case=='changed_controls':model.threshold=.3;return model.partial_fit(q)
    return model

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case,message in GUARDS.items():
            error=None
            try:source(case)
            except (ValueError,AttributeError) as e:error=type(e).__name__+': '+str(e)
            assert bool(error)==(case!='changed_controls'),(case,error)
            run=subprocess.run([str(args.executable.resolve()),case],capture_output=True,text=True);output=run.stdout+run.stderr
            assert run.returncode and message in output,(case,output)
            assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,output)
            checks.append(dict(case=case,source_error=error,native_subset=case=='changed_controls',passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('11 paired sparse Birch rejections and one native fixed-controls guard PASS')
if __name__=='__main__':main()
