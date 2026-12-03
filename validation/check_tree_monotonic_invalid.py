"""Paired monotonic-tree feature, output and constraint validation."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(a.executable);guards=[]
    modes=['length','empty','values','int_min','multi_reg','zero_multi','multi_class','multiclass',
           'nanfit','zero_nan','zero_weight_nan','nanquery','nanpath','zero_nan_query']
    for mode in modes:
        x=np.arange(162,dtype=float).reshape(81,2)/81;y=np.exp(x[:,0]);w=np.ones(81)
        cst=[1,-1]
        if mode=='length':cst=[1]
        if mode=='empty':cst=[]
        if mode=='values':cst=[2,-1]
        if mode=='int_min':cst=[-2147483648,0]
        if mode in ('zero_multi','zero_nan'):cst=[0,0]
        model=DecisionTreeRegressor(monotonic_cst=cst)
        if mode in ('multi_class','multiclass'):
            model=DecisionTreeClassifier(monotonic_cst=cst)
            y=np.arange(81)%3 if mode=='multiclass' else np.column_stack([np.arange(81)%2]*2)
        if mode in ('multi_reg','zero_multi'):y=np.column_stack([y,y])
        if mode in ('nanfit','zero_nan','zero_weight_nan'):x[0,0]=np.nan
        if mode=='zero_weight_nan':w[0]=0
        try:
            model.fit(x,y,sample_weight=w)
            if mode in ('nanquery','nanpath','zero_nan_query'):
                x[0,0]=np.nan
                if mode=='zero_nan_query':model.monotonic_cst=[0,0]
                if mode=='nanpath':model.decision_path(x)
                else:model.predict(x)
        except ValueError as error:source=type(error).__name__
        else:raise AssertionError(('source accepted',mode))
        p=subprocess.run([str(a.executable),mode],capture_output=True,text=True)
        output=p.stdout+p.stderr
        assert p.returncode!=0 and 'fscikit-learn:' in output and 'unexpectedly' not in output
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
        guards.append(dict(mode=mode,source=source,native_returncode=p.returncode,passed=True))
    assert digest==sha(a.executable)
    a.report.write_text(json.dumps(dict(passed=True,guards=guards,executable_sha256=digest,
                                      validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(guards),'monotonic tree validation pairs PASS',flush=True)


if __name__=='__main__':main()
