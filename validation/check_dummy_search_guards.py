"""Source/native Dummy clone and explicit-None rejection checks."""
from pathlib import Path
import argparse,json,subprocess,warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.dummy import DummyClassifier,DummyRegressor

def main():
 p=argparse.ArgumentParser();p.add_argument('--executable',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
 x=np.array([[i,np.sin(i)] for i in range(1,19)]);yi=np.array([[i%2,1-i%2] for i in range(1,19)]);records=[]
 for mode in ['unfitted_class','unfitted_reg','none_class','none_class_sparse','none_reg','none_quantile']:
  failure=None
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if mode=='unfitted_class':clone(DummyClassifier(strategy='constant',constant=[0,1]).fit(x,yi)).predict(x)
    elif mode=='unfitted_reg':clone(DummyRegressor(strategy='constant',constant=[.4,1.2]).fit(x,x)).predict(x)
    elif mode=='none_class':DummyClassifier(strategy='constant',constant=None).fit(x,yi[:,0])
    elif mode=='none_class_sparse':DummyClassifier(strategy='constant',constant=None).fit(csr_matrix(x),csr_matrix(yi))
    elif mode=='none_reg':DummyRegressor(strategy='constant',constant=None).fit(x,x)
    else:DummyRegressor(strategy='quantile',quantile=None).fit(x,x)
  except (ValueError,TypeError) as exc:failure=type(exc).__name__
  assert failure,mode
  run=subprocess.run([str(a.executable.resolve()),mode],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  assert run.returncode!=0 and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout and 'Fortran runtime error' not in run.stdout,(mode,run.stdout)
  records.append(dict(mode=mode,source_exception=failure,native_output=run.stdout))
 # None remains valid when the corresponding strategy does not consume it.
 DummyClassifier(strategy='prior',constant=None).fit(x,yi)
 DummyRegressor(strategy='mean',constant=None,quantile=None).fit(x,x)
 boundary=yi.copy();boundary[:,0]=np.iinfo(np.int32).min
 pred=DummyClassifier(strategy='constant',constant=[np.iinfo(np.int32).min,1]).fit(x,boundary).predict(x)
 assert np.all(pred[:,0]==np.iinfo(np.int32).min) and np.all(pred[:,1]==1)
 a.report.write_text(json.dumps(dict(minimum_native_integer_class_round_trip=True,status='passed',guards=len(records),irrelevant_none_parameters_accepted=True,records=records),indent=2)+'\n')
 print(len(records),'dummy rejection contracts passed',flush=True)
if __name__=='__main__':main()
