"""Require isolated diagnostics for histogram scoring configuration errors."""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CASES={
    'unknown':'HistGradientBoosting unknown scoring',
    'mode':'HistGradientBoosting early_stopping_mode must be explicit or auto',
    'warm':'HistGradientBoosting warm-start scorer was not initialized',
    'classification':'HistGradientBoosting classification scoring requires a classifier',
    'roc_multiclass':'HistGradientBoosting roc_auc requires binary classes',
    'log_oneclass':'log_loss needs at least two fitted classes',
    'max_weights':'HistGradientBoosting max_error scorer does not accept sample weights',
}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
    x=np.arange(1.,10.)[:,None];y=x[:,0];labels=np.tile(np.arange(3),3)
    def source_rejection(case):
        reg=HistGradientBoostingRegressor(early_stopping=True,validation_fraction=None,max_iter=1)
        clf=HistGradientBoostingClassifier(early_stopping=True,validation_fraction=None,max_iter=1)
        try:
            if case=='unknown':reg.set_params(scoring='unknown').fit(x,y)
            elif case=='mode':reg.set_params(early_stopping='yes').fit(x,y)
            elif case=='warm':
                reg.set_params(early_stopping=False).fit(x,y)
                reg.set_params(early_stopping=True,warm_start=True,max_iter=2,scoring='r2').fit(x,y)
            elif case=='classification':reg.set_params(scoring='neg_log_loss').fit(x,y)
            elif case=='roc_multiclass':clf.set_params(scoring='roc_auc').fit(x,labels)
            elif case=='log_oneclass':clf.set_params(scoring='neg_log_loss').fit(x,labels*0)
            elif case=='max_weights':reg.set_params(scoring='neg_max_error').fit(x,y,sample_weight=np.ones(9))
        except (ValueError,TypeError,AttributeError) as error:
            return type(error).__name__
        raise AssertionError(('sklearn unexpectedly accepted',case))
    exe=args.executable.resolve();digest=hashlib.sha256(exe.read_bytes()).hexdigest();checks=[]
    for case,expected in CASES.items():
        run=subprocess.run([str(exe),case],capture_output=True,text=True)
        output=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in output and expected in output,(case,output)
        checks.append(dict(case=case,expected=expected,passed=True,source_rejection=source_rejection(case)))
    assert hashlib.sha256(exe.read_bytes()).hexdigest()==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,native_sha256=digest,checks=checks),indent=2)+'\n')
    print(len(checks),'histogram scoring guards passed')

if __name__=='__main__':main()
