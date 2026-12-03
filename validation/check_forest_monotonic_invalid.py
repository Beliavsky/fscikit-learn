"""Paired forest constraint checks and first-component query validation."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);guards=[]
    for mode in ['length','empty','values','int_min','multi_reg','multi_class','multiclass',
                 'nanquery','nanpath','nanapply','first_cst','first_mae','grow_bad','zero_query']:
        x=np.arange(162,dtype=float).reshape(81,2)/81;y=np.exp(x[:,0]);cst=[1,-1]
        if mode=='length':cst=[1]
        if mode=='empty':cst=[]
        if mode=='values':cst=[2,-1]
        if mode=='int_min':cst=[-2147483648,0]
        if mode=='zero_query':cst=[0,0]
        model=RandomForestRegressor(n_estimators=3,random_state=0,monotonic_cst=cst)
        if mode in ('multi_class','multiclass'):
            model=RandomForestClassifier(n_estimators=3,random_state=0,monotonic_cst=cst)
            y=np.arange(81)%3 if mode=='multiclass' else np.column_stack([np.arange(81)%2]*2)
        if mode=='multi_reg':y=np.column_stack([y,y])
        try:
            if mode=='first_cst':
                model.fit(x,y);model.set_params(warm_start=True,n_estimators=5,monotonic_cst=None)
            if mode=='first_mae':
                model.set_params(monotonic_cst=None,criterion='absolute_error');model.fit(x,y)
                model.set_params(warm_start=True,n_estimators=5,criterion='squared_error')
            if mode=='grow_bad':
                model.set_params(monotonic_cst=None);model.fit(x,y)
                model.set_params(warm_start=True,n_estimators=5,monotonic_cst=[2])
            model.fit(x,y)
            x[0,0]=np.nan
            if mode=='nanpath':model.decision_path(x)
            elif mode=='nanapply':model.apply(x)
            else:model.predict(x)
        except ValueError as error:source=type(error).__name__
        else:raise AssertionError(('source accepted',mode))
        p=subprocess.run([str(a.executable),mode],capture_output=True,text=True);output=p.stdout+p.stderr
        assert p.returncode and 'fscikit-learn:' in output and 'unexpectedly' not in output,(mode,output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
        guards.append(dict(mode=mode,source=source,native_returncode=p.returncode,passed=True))
    assert digest==sha(a.executable)
    a.report.write_text(json.dumps(dict(passed=True,guards=guards,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(guards),'forest monotonic validation pairs PASS',flush=True)


if __name__=='__main__':main()
