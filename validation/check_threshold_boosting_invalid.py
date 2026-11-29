"""Source-matched child validation through fixed/tuned threshold wrappers."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import FixedThresholdClassifier,TunedThresholdClassifierCV

CASES={'fixed_classic_nan_fit':'X contains NaN or infinity',
       'tuned_classic_nan_fit':'X contains NaN or infinity',
       'classic_nan_query':'X contains NaN or infinity',
       'category_inf':'categorical values must be finite or NaN',
       'constraint_width':'monotonic constraint width mismatch',
       'constant_curve':'threshold curve endpoints are too close for optimization'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();results=[]
    for name,message in CASES.items():
        i=np.arange(1,25);x=np.column_stack([np.sin(i),np.cos(i),i%3]);y=i%2
        base=GradientBoostingClassifier(n_estimators=3) if 'classic' in name else HistGradientBoostingClassifier(max_iter=3,min_samples_leaf=3)
        if 'nan_fit' in name:x[0,0]=np.nan
        if name=='category_inf':base.set_params(categorical_features=[2]);x[0,2]=np.inf
        if name=='constraint_width':base.set_params(monotonic_cst=[1,0])
        if name=='constant_curve':x[:]=0
        wrapper=TunedThresholdClassifierCV(base,cv=3) if name.startswith('tuned') or name in ['constraint_width','constant_curve'] else FixedThresholdClassifier(base)
        try:
            wrapper.fit(x,y)
            if name=='classic_nan_query':x[0,0]=np.nan;wrapper.predict(x)
        except ValueError as error:source_error=str(error)
        else:raise AssertionError((name,'source accepted input'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'source-matched boosting threshold rejections passed')

if __name__=='__main__':main()
