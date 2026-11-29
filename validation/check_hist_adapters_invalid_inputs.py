"""Histogram meta-adapter and nullable parameter diagnostics."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CASES={
 'unknown':'unsupported native search parameter: unknown_parameter',
 'early_text':'histogram early_stopping text must be auto',
 'early_integer':'parameter value must be logical',
 'validation_text':'parameter value must be numeric',
 'depth_real':'parameter value must be integer',
 'depth_zero':'histogram search max_depth must be positive or None',
 'leaves_zero':'histogram search max_leaf_nodes must be at least two or None',
 'validation_zero':'histogram search validation fraction must be in (0,1)',
 'validation_count_zero':'histogram search validation count must be positive',
 'loss':'HistGradientBoostingRegressor unknown loss',
 'scoring':'HistGradientBoosting unknown scoring',
 'categorical':'histogram categorical_features replacement supports None or from_dtype',
 'loss_none':'parameter value must be text',
 'random_none':'parameter value must be integer',
 'monotonic':'histogram search monotonic_cst replacement supports only None',
 'max_features':'parameter value must be numeric',
 'cv_log_proba':'CV estimator has no native predict_log_proba',
 'kind':'parameter value has invalid kind',
}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
 ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 import numpy as np
 from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
 from sklearn.model_selection import cross_val_predict
 source_params={'unknown':{'unknown_parameter':2},'early_text':{'early_stopping':'yes'},
  'early_integer':{'early_stopping':1},'validation_text':{'validation_fraction':'none'},
  'depth_real':{'max_depth':2.},'depth_zero':{'max_depth':0},'leaves_zero':{'max_leaf_nodes':0},
  'validation_zero':{'validation_fraction':0.},'validation_count_zero':{'validation_fraction':0},'loss':{'loss':'unknown'},'scoring':{'scoring':'unknown'},
  'categorical':{'categorical_features':'bad'},'loss_none':{'loss':None},
  'monotonic':{'monotonic_cst':'bad'},'max_features':{'max_features':'sqrt'}}
 def source_reject(case):
  if case not in source_params and case!='cv_log_proba':return None
  x=np.column_stack([np.arange(24.),np.zeros(24)]);y=x[:,0]
  try:
   if case=='cv_log_proba':cross_val_predict(HistGradientBoostingClassifier(max_iter=1),x,np.arange(24)%2,
                                           cv=3,method='predict_log_proba')
   else:HistGradientBoostingRegressor(max_iter=1,early_stopping=case=='scoring').set_params(**source_params[case]).fit(x,y)
  except (ValueError,TypeError,AttributeError) as error:return type(error).__name__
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
 print(len(checks),'histogram adapter guards passed')

if __name__=='__main__':main()
