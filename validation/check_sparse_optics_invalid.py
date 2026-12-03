"""Paired invalid inputs for CSR OPTICS estimators and functional graphs."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from sklearn.cluster import OPTICS,compute_optics_graph
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
CASES=['samples','radius','eps','xi','xi_one','method','nonfinite','minkowski_update','sparse_metric','fraction','precomputed_shape','precomputed_short','precomputed_negative']
def source(case):
    x=csr_matrix(np.array([0,.1,.2,5,5.1,5.2,20.])[:,None]);options=dict(min_samples=2,metric='euclidean',cluster_method='dbscan',max_eps=1.,eps=.3)
    if case=='samples':options['min_samples']=8
    if case=='radius':options['max_eps']=-1
    if case=='eps':options['eps']=2
    if case=='xi':options['xi']=-1
    if case=='xi_one':options.update(xi=1.,cluster_method='xi')
    if case=='method':options['cluster_method']='bad'
    if case=='nonfinite':x.data[0]=np.nan
    if case=='minkowski_update':options['metric']='minkowski'
    if case=='sparse_metric':options['metric']='chebyshev'
    if case=='fraction':return compute_optics_graph(x,min_samples=-.1,max_eps=1.,metric='euclidean',p=2,metric_params=None,algorithm='brute',leaf_size=30,n_jobs=1)
    if case.startswith('precomputed'):options['metric']='precomputed'
    if case=='precomputed_short':x=csr_matrix((np.zeros(3),np.arange(3),np.arange(4)),shape=(3,3))
    if case=='precomputed_negative':x=csr_matrix(np.array([[0,-1,2],[1,0,1],[2,1,0.]]))
    return OPTICS(**options).fit(x)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();digest=sha(args.executable);checks=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case in CASES:
            error=None
            try:source(case)
            except (ValueError,TypeError,AttributeError,ArithmeticError) as e:error=type(e).__name__+': '+str(e)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True);out=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in out,(case,out)
            assert not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,out)
            checks.append(dict(case=case,source_error=error,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('13 paired sparse OPTICS guard checks PASS')
if __name__=='__main__':main()
