"""Compare absence of outlier default score/probability methods with sklearn."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);records=[]
    x=np.sin(np.arange(108,dtype=float).reshape(36,3))
    for mode in ['default','default_y','probability']:
        model=Pipeline([('scale',StandardScaler(with_mean=False)),('detector',SGDOneClassSVM(max_iter=8,tol=None,random_state=42))]).fit(x)
        try:
            if mode=='default':model.score(x)
            elif mode=='default_y':model.score(x,np.arange(36)%2)
            else:model.predict_proba(x)
        except AttributeError as e:message=str(e)
        else:raise AssertionError('Source invented an outlier score/probability method')
        run=subprocess.run([str(a.executable),mode],capture_output=True,text=True);output=run.stdout+run.stderr
        passed=run.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output
        records.append(dict(mode=mode,source_error=message,native_returncode=run.returncode,passed=passed))
    assert sha(a.executable)==digest
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,native_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n');print('Outlier absent-method guards:',passed,flush=True);assert passed


if __name__=='__main__':main()
