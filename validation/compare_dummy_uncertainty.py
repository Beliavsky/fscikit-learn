"""Dummy return_std and sparse posterior prefixes versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge,BayesianRidge,ARDRegression
from sklearn.gaussian_process import GaussianProcessRegressor

def base(kind,outputs=1):
 return DummyRegressor(strategy=['mean','median','quantile','constant'][kind],**(dict(quantile=.37) if kind==2 else dict(constant=.4*np.arange(1,outputs+1)) if kind==3 else {}))

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False);a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={});maximum=0.
 for obj in [DummyRegressor,Pipeline,FunctionTransformer,FrozenEstimator,IterativeImputer,Ridge,BayesianRidge,ARDRegression,GaussianProcessRegressor]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 raw=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,19)]);oldy=raw[:10,1].copy();x=raw.copy();x[2::3,0]=-99;x[3::4,2]=-99;q=x[:6].copy();q[q!=-99]+=.13
 for mode in ['unfitted_dense','unfitted_sparse','sparse_ridge','sparse_bayes','sparse_ard','sparse_gp']:
  try:
   if mode.startswith('unfitted'):DummyRegressor().predict(np.empty((2,0)) if mode.endswith('dense') else sparse.csr_matrix((2,0)),return_std=True)
   else:
    leaf={'sparse_ridge':Ridge(),'sparse_bayes':BayesianRidge(),'sparse_ard':ARDRegression(),'sparse_gp':GaussianProcessRegressor()}[mode]
    model=Pipeline([('csr',FunctionTransformer(sparse.csr_matrix)),('reg',leaf)])
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');IterativeImputer(estimator=model,missing_values=-99,max_iter=1,sample_posterior=True).fit_transform(x)
  except (ValueError,TypeError,AttributeError) as error:report['source_guards'][mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 def compare(name,header,parts,discrete=0):
  nonlocal maximum
  folder=a.output_dir/name;folder.mkdir(exist_ok=True);source=folder/'input.txt';source.write_text(header+'\n')
  expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
  proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],text=True,capture_output=True,timeout=120);(folder/'actual.txt').write_text(proc.stdout+proc.stderr)
  assert proc.returncode==0,(name,proc.stdout,proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
  error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error)
  np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=2e-10,err_msg=name)
  if discrete:np.testing.assert_array_equal(actual[:discrete],expected[:discrete])
  report['cases'].append(dict(name=name,maximum_absolute_error=error));save()
 for kind,(outputs,rank),weighted,train_storage,query_storage,query_kind in itertools.product(range(4),[(1,0),(1,1),(3,1)],range(2),range(2),range(2),range(5)):
  if query_kind==4 and query_storage==0:continue
  train=np.array([[np.sin(.19*i*j) for j in range(1,5)] for i in range(1,14)]);y=np.array([[np.sin(.21*i*j)+j for j in range(1,outputs+1)] for i in range(1,14)]);weight=1+.1*(np.arange(13)%5) if weighted else None
  model=base(kind,outputs).fit(train if not train_storage else sparse.csr_matrix(train),y[:,0] if rank==0 else y,sample_weight=weight)
  query=[np.zeros((0,2)),np.zeros((5,0)),np.full((4,5),np.nan),np.tile([np.inf,-np.inf],(7,1)),sparse.csr_matrix((7,100000000))][query_kind]
  mean,std=model.predict(query if not query_storage else sparse.csr_matrix(query),return_std=True);np.testing.assert_array_equal(std,np.zeros_like(std))
  parts=[[query.shape[0],outputs,query.shape[0],outputs],mean,std]
  if outputs==1:parts.append(std)
  cfg=[kind,outputs,rank,weighted,train_storage,query_storage,query_kind];compare('direct_'+'_'.join(map(str,cfg)),'0\n'+' '.join(map(str,cfg)),parts,4)
 for mode,kind,seed,variant,posterior in itertools.product(range(4),range(4),[0,42],range(2),range(2)):
  oldx=x[:10,1:].copy();oldx[oldx==-99]=0;leaf=base(kind)
  if mode==1:leaf=Pipeline([('leaf',leaf)])
  if mode==2:leaf=FrozenEstimator(leaf.fit(oldx,oldy))
  prototype=Pipeline([('csr',FunctionTransformer(sparse.csr_matrix)),('reg',leaf)])
  if mode==3:prototype=FrozenEstimator(prototype.fit(oldx,oldy))
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');model=IterativeImputer(estimator=prototype,missing_values=-99,max_iter=3,tol=0,random_state=seed,sample_posterior=bool(posterior),**(dict(n_nearest_features=2,imputation_order='random',add_indicator=True) if variant else {}));z=model.fit_transform(x);first=model.transform(q);second=model.transform(q)
  parts=[[model.n_iter_,model.n_features_with_missing_,len(model.imputation_sequence_)],z,first,second]
  for record in model.imputation_sequence_:parts.append([record.feat_idx,len(record.neighbor_feat_idx),*record.neighbor_feat_idx])
  cfg=[mode,kind,seed,variant,posterior];compare('imputer_'+'_'.join(map(str,cfg)),'1\n'+' '.join(map(str,cfg)),parts,3)
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} dummy uncertainty configurations PASS; max error {maximum:.3g}',flush=True)
if __name__=='__main__':main()
