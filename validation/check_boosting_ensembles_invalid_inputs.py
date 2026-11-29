"""Matched validation boundaries for voting and stacking boosting children."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import sklearn
from sklearn.ensemble import (VotingClassifier, StackingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression

CASES = dict(classic_nan_fit='X contains NaN or infinity', classic_nan_query='X contains NaN or infinity',
    hist_category_inf='categorical values must be finite or NaN',
    single_probability_width='voting base probability shape mismatch',
    stack_final_nan_fit='X contains NaN or infinity',stack_final_nan_query='X contains NaN or infinity')

def source(case):
    rows=np.arange(1,25);x=np.column_stack([np.sin(rows),np.cos(rows),rows%3]);y=rows%2
    hc=HistGradientBoostingClassifier(max_iter=2,min_samples_leaf=3,early_stopping=False)
    hr=HistGradientBoostingRegressor(max_iter=2,min_samples_leaf=3,early_stopping=False)
    if case.startswith('classic'):base=GradientBoostingClassifier(n_estimators=2)
    else:base=hc
    if case=='hist_category_inf':hc.set_params(categorical_features=[2]);x[0,2]=np.inf
    if case.endswith('nan_fit'):x[0,0]=np.nan
    if case.startswith('stack'):
        model=StackingRegressor([('a',hr),('b',hr)],final_estimator=LinearRegression(),cv=3,passthrough=True)
        model.fit(x,rows);x[0,0]=np.nan;return model.predict(x)
    if case=='single_probability_width':y[:]=0
    model=VotingClassifier([('a',base),('b',GaussianNB() if case=='single_probability_width' else base)],voting='soft')
    model.fit(x,y)
    if case.endswith('nan_query'):x[0,0]=np.nan
    return model.predict_proba(x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
    ap.add_argument('--profile',required=True);args=ap.parse_args();checks=[]
    for case,diagnostic in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:source(case)
            except (ValueError,TypeError,AttributeError) as error:source_error=type(error).__name__
            else:raise AssertionError(('source accepted',case))
        run=subprocess.run([str(args.executable.resolve()),case],capture_output=True,text=True)
        output=run.stdout+run.stderr
        assert run.returncode!=0 and diagnostic in output,(case,output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(case,output)
        checks.append(dict(case=case,expected=diagnostic,source_error=source_error,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,checks=checks,
        sklearn=sklearn.__version__,executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print(len(checks),'matched boosting voting/stacking rejections passed')

if __name__=='__main__':main()
