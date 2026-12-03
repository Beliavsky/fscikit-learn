"""Paired IsolationForest input/control rejections with accepted NaN feature values."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import NotFittedError
ACTIONS=['empty','weights','weight_shape','fraction','contamination','features','unfitted','query_width','empty_query','warm_decrease','warm_features']

def source(action):
    x=np.tile(np.arange(6.)[:,None],(1,3));x[0,:]=np.nan;w=None
    model=IsolationForest(n_estimators=3,random_state=7)
    if action=='empty':x=x[:0]
    if action=='weights':w=np.ones(6);w[0]=np.nan
    if action=='weight_shape':w=np.ones(5)
    if action=='fraction':model.set_params(max_samples=1.1)
    if action=='contamination':model.set_params(contamination=.6)
    if action=='features':model.set_params(max_features=4)
    if action=='unfitted':return model.score_samples(x)
    if action=='warm_features':
        model.set_params(max_features=1);model.fit(x);model.set_params(warm_start=True,n_estimators=5,max_features=1.)
    model.fit(x,sample_weight=w)
    if action=='warm_features':return model.score_samples(x)
    if action=='query_width':return model.score_samples(x[:,:2])
    if action=='empty_query':return model.score_samples(x[:0])
    if action=='warm_decrease':model.set_params(warm_start=True,n_estimators=2);model.fit(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();checks=[]
    for action in ACTIONS:
        error=None
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');source(action)
        except (ValueError,NotFittedError) as exc:error=str(exc)
        p=subprocess.run([str(a.executable.resolve()),action],capture_output=True,text=True)
        checks.append(dict(action=action,source_error=error,returncode=p.returncode,
                           passed=error is not None and p.returncode==1 and 'fscikit-learn:' in p.stdout))
    passed=all(r['passed'] for r in checks);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    a.report.write_text(json.dumps(dict(verification_complete=passed,checks=checks,executable_sha256=sha(a.executable),
        validator_sha256=sha(__file__)),indent=2)+'\n')
    print('IsolationForest paired guards:',sum(r['passed'] for r in checks),'/',len(checks),flush=True)
    raise SystemExit(not passed)

if __name__=='__main__':main()
