"""Paired rejections for unsupported CART missing-data fits and invalid arrays."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor
ACTIONS=['absolute','random_absolute','extra_absolute','empty','alpha','multi_target',
         'infinity','overflow','target','weights','weight_shape','poisson']

def source(action):
    x=np.array([0,1,2,3,np.nan,np.nan])[:,None];y=np.array([0,0,1,1,0,0]);w=None
    model=DecisionTreeRegressor()
    if action=='absolute':model.set_params(criterion='absolute_error')
    if action=='random_absolute':model.set_params(splitter='random',criterion='absolute_error')
    if action=='extra_absolute':model=ExtraTreeRegressor(criterion='absolute_error')
    if action=='empty':x=x[:0];y=y[:0]
    if action=='alpha':model.set_params(ccp_alpha=-1.)
    if action=='multi_target':y=np.tile(y[:,None],(1,2)).astype(float);y[0,1]=np.nan
    if action=='infinity':x[0,0]=np.inf
    if action=='overflow':x[0,0]=1.e40
    if action=='target':y=y.astype(float);y[0]=np.nan
    if action=='weights':w=np.ones(6);w[0]=np.nan
    if action=='weight_shape':w=np.ones(5)
    if action=='poisson':model.set_params(criterion='poisson');y[0]=-1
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
                            passed=error is not None and p.returncode==1 and 'fscikit-learn:' in p.stdout,
                            stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    a.report.write_text(json.dumps(dict(verification_complete=passed,checks=records,
        executable_sha256=sha(a.executable),validator_sha256=sha(__file__)),indent=2)+'\n')
    print('CART missing training guards:',sum(r['passed'] for r in records),'/',len(records),flush=True)
    raise SystemExit(not passed)

if __name__=='__main__':main()
