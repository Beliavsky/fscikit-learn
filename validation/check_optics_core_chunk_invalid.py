"""Pair OPTICS CSR working-memory conversion failures with sklearn configuration."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import OPTICS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();digest=sha(args.executable);checks=[]
    x=csr_matrix(np.array([0,.1,.2,5,5.1,5.2,20.])[:,None])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case,memory in [('budget_nan',np.nan),('budget_inf',np.inf),('budget_overflow',np.finfo(float).max)]:
            error=None
            try:
                with sklearn.config_context(working_memory=memory):OPTICS(min_samples=2,metric='euclidean',cluster_method='dbscan',max_eps=1,eps=.3).fit(x.copy())
            except (ValueError,TypeError,ArithmeticError) as e:error=type(e).__name__+': '+str(e)
            assert error,case
            run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True);out=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in out and 'working_memory' in out,(case,out)
            assert not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,out)
            checks.append(dict(case=case,source_error=error,passed=True))
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,checks=checks,executable_sha256=digest,validator_sha256=sha(__file__),sklearn=sklearn.__version__),indent=2)+'\n')
    print('3 paired OPTICS core-budget conversion guards PASS')
if __name__=='__main__':main()
