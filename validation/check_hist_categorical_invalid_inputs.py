"""Categorical public controls and native low-level precondition diagnostics."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CASES={
 'mask':'HistGradientBoosting categorical mask width mismatch',
 'index':'HistGradientBoosting categorical indices must be in 1..n_features',
 'both':'HistGradientBoosting categorical indices and mask are mutually exclusive',
 'cardinality':'HistGradientBoosting categorical cardinality exceeds max_bins',
 'monotonic':'HistGradientBoosting categorical features cannot have monotonic constraints',
 'fit_inf':'HistGradientBoosting categorical values must be finite or NaN',
 'predict_inf':'HistGradientBoosting categorical values must be finite or NaN',
 'mapper_mask':'histogram categorical mask width mismatch',
 'mapper_missing':'histogram categorical features require known categories',
 'mapper_numeric':'histogram numeric feature has known categories',
 'mapper_nan':'histogram known categories must be finite',
 'mapper_inf':'histogram known categories must be finite',
 'mapper_range':'histogram known categories must be in [0,254]',
 'mapper_fraction':'histogram known categories must be integers',
 'mapper_order':'histogram known categories must strictly increase',
 'mapper_cardinality':'histogram category count exceeds max_bins',
 'tree_monotonic':'histogram categorical features cannot have monotonic constraints',
}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
 ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 import numpy as np
 from sklearn.ensemble import HistGradientBoostingRegressor
 def source_reject(case):
  if case not in ['mask','index','cardinality','monotonic','fit_inf','predict_inf']:return None
  x=np.column_stack([np.arange(120)%4,np.zeros(120)]).astype(float);y=x[:,0].copy()
  kw=dict(categorical_features=[True,False],max_iter=1)
  if case=='mask':kw['categorical_features']=[True]
  if case=='index':kw['categorical_features']=[-1]
  if case=='cardinality':kw['max_bins']=3
  if case=='monotonic':kw['monotonic_cst']=[1,0]
  if case=='fit_inf':x[0,0]=np.inf
  try:
   model=HistGradientBoostingRegressor(**kw).fit(x,y)
   if case=='predict_inf':x[0,0]=np.inf;model.predict(x)
  except ValueError as error:return type(error).__name__
  raise AssertionError(('Source unexpectedly accepted',case))
 exe=args.executable.resolve();digest=hashlib.sha256(exe.read_bytes()).hexdigest();checks=[]
 for case,expected in CASES.items():
  run=subprocess.run([str(exe),case],capture_output=True,text=True);out=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in out and expected in out,(case,out)
  source=source_reject(case)
  checks.append(dict(case=case,expected=expected,passed=True,source_rejection=source,
                     scope='source_rejection' if source else 'native_precondition'))
 assert hashlib.sha256(exe.read_bytes()).hexdigest()==digest
 args.report.write_text(json.dumps(dict(verification_complete=True,native_sha256=digest,checks=checks),indent=2)+'\n')
 print(len(checks),'categorical guards passed (6 matched Source rejections; 11 native preconditions)')

if __name__=='__main__':main()
