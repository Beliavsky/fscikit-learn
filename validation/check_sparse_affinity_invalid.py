"""Paired sparse AffinityPropagation fit/predict and stale-center failures."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import AffinityPropagation
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
CASES=['unfitted','nonfinite','precomputed_sparse','query_width','query_nonfinite','damping','preferences','stale_width']
def source(case):
    a=np.column_stack([[-3.,-2.,-1.,1.,2.,3.],np.zeros(6)]);x=csr_matrix(a);q=x.copy();options=dict(preference=-5,random_state=0)
    if case=='unfitted':return AffinityPropagation().predict(x)
    if case=='nonfinite':x.data[0]=np.nan
    if case=='precomputed_sparse':options['affinity']='precomputed'
    if case=='damping':options['damping']=np.nan
    if case=='preferences':options['preference']=np.array([])
    model=AffinityPropagation(**options)
    if case=='stale_width':
        model.fit(a);model.affinity='precomputed';s=-np.ones((6,6));np.fill_diagonal(s,0);model.fit(s);return model.predict(np.zeros((6,6)))
    model.fit(x)
    if case=='query_width':return model.predict(csr_matrix((6,3)))
    if case=='query_nonfinite':q.data[0]=np.nan;return model.predict(q)
    return model

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case in CASES:
            error=None
            try:source(case)
            except (ValueError,TypeError,AttributeError,IndexError) as e:error=type(e).__name__+': '+str(e)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True);out=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in out,(case,out)
            assert not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,out)
            checks.append(dict(case=case,source_error=error,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('8 paired sparse AffinityPropagation guard checks PASS')
if __name__=='__main__':main()
