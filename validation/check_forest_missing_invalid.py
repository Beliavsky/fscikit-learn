"""Paired missing-feature forest rejections, including no-growth warm validation."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,ExtraTreesRegressor
ACTIONS=['absolute_rf','absolute_extra','infinity','overflow','target','weights','weight_shape','empty','oob',
         'warm_absolute','warm_infinity','warm_overflow']

def source(action):
    x=np.array([0,1,2,3,np.nan,np.nan])[:,None];labels=np.array([0,0,1,1,0,0]);y=2.*labels;w=None
    model=RandomForestRegressor(n_estimators=3,random_state=0)
    if action in ['infinity','weights','empty','oob','warm_infinity']:model=RandomForestClassifier(n_estimators=3,random_state=0);y=labels
    if action=='absolute_rf':model.set_params(criterion='absolute_error')
    if action=='absolute_extra':model=ExtraTreesRegressor(n_estimators=3,criterion='absolute_error')
    if action.startswith('warm_'):
        model.fit(x,y);model.set_params(warm_start=True)
    if action=='warm_absolute':model.set_params(criterion='absolute_error')
    if action in ['infinity','warm_infinity']:x[0,0]=np.inf
    if action in ['overflow','warm_overflow']:x[0,0]=1.e40
    if action=='target':y[0]=np.nan
    if action=='weights':w=np.ones(6);w[0]=np.nan
    if action=='weight_shape':w=np.ones(5)
    if action=='empty':x=x[:0];y=y[:0]
    if action=='oob':model.set_params(bootstrap=False,oob_score=True)
    model.fit(x,y,sample_weight=w)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();records=[]
    for action in ACTIONS:
        error=None
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');source(action)
        except ValueError as exc:error=str(exc)
        p=subprocess.run([str(a.executable.resolve()),action],capture_output=True,text=True)
        records.append(dict(action=action,source_error=error,returncode=p.returncode,
                            passed=error is not None and p.returncode==1 and 'fscikit-learn:' in p.stdout))
    passed=all(r['passed'] for r in records);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    a.report.write_text(json.dumps(dict(verification_complete=passed,checks=records,
        executable_sha256=sha(a.executable),validator_sha256=sha(__file__)),indent=2)+'\n')
    print('Missing-forest paired guards:',sum(r['passed'] for r in records),'/',len(records),flush=True)
    raise SystemExit(not passed)

if __name__=='__main__':main()
