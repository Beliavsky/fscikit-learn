"""Source/native EllipticEnvelope unsupported storage/fit options and score guards."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.covariance import EllipticEnvelope
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);records=[]
    i=np.arange(1,37,dtype=float);x=np.column_stack([np.sin(i),np.cos(.3*i),np.sin(.7*i)]);w=np.ones(36);y=2*(np.arange(36)%2)-1
    for mode in ['fit_weights','sparse_fit','sparse_query','probability','missing_y','zero_score_weights']:
        model=Pipeline([('scale',StandardScaler(with_mean=False)),('detector',EllipticEnvelope(random_state=42))])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                if mode=='fit_weights':model.fit(x,detector__sample_weight=w)
                elif mode=='sparse_fit':model.fit(csr_matrix(x))
                else:
                    model.fit(x)
                    if mode=='sparse_query':model.predict(csr_matrix(x))
                    elif mode=='probability':model.predict_proba(x)
                    elif mode=='missing_y':model.score(x)
                    else:model.score(x,y,sample_weight=np.zeros(36))
            except (TypeError,ValueError,AttributeError,ZeroDivisionError) as e:source=dict(type=type(e).__name__,message=str(e))
            else:raise AssertionError('Expected Source rejection: '+mode)
        run=subprocess.run([str(a.executable),mode],capture_output=True,text=True);output=run.stdout+run.stderr
        passed=run.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output
        records.append(dict(mode=mode,source_error=source,native_returncode=run.returncode,passed=passed))
    assert sha(a.executable)==digest
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,native_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n');print('Envelope guards:',passed,flush=True);assert passed


if __name__=='__main__':main()
