"""Configured RANSAC bases against raw sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.linear_model import RANSACRegressor,LinearRegression,Ridge,TweedieRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.frozen import FrozenEstimator

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=True);a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={},weight_adapter='fit_weight alias; weighted public scores compared with fitted estimator under disabled routing')
 for obj in [RANSACRegressor,LinearRegression,Ridge,Pipeline,StandardScaler,DecisionTreeRegressor,TransformedTargetRegressor,TweedieRegressor,FrozenEstimator]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 rng=np.random.RandomState(821);x=rng.normal(size=(36,3));linear=np.column_stack([2*x[:,0]-1.5*x[:,2]+.5,-.7*x[:,0]+.5*x[:,1]+.8]);linear+=rng.normal(scale=.008,size=linear.shape);w=1+.1*(np.arange(36)%5)
 def ridge():return Ridge(alpha=.05,solver='lsqr',tol=1e-12).set_fit_request(sample_weight='fit_weight').set_score_request(sample_weight=True)
 def scaler():return StandardScaler(with_mean=False).set_fit_request(sample_weight=False)
 def model(kind,outputs,rank,clean):
  leaf=LinearRegression().set_fit_request(sample_weight='fit_weight').set_score_request(sample_weight=True) if kind==0 else ridge()
  if kind in [2,3,4,6,8]:
   if kind==8:leaf=RANSACRegressor(estimator=LinearRegression().set_fit_request(sample_weight='fit_weight').set_score_request(sample_weight=True),min_samples=4,max_trials=10,residual_threshold=.35,random_state=7)
   if kind==4:leaf=DecisionTreeRegressor(max_depth=3,random_state=7).set_fit_request(sample_weight='fit_weight').set_score_request(sample_weight=True)
   if kind==6:leaf=TweedieRegressor(alpha=.01,power=1.5,link='log',tol=1e-10,max_iter=400).set_fit_request(sample_weight='fit_weight').set_score_request(sample_weight=True)
   leaf=Pipeline([('scale',scaler()),('reg',leaf)])
   if kind==3:leaf=Pipeline([('scale',scaler()),('reg',leaf)])
  if kind==5:leaf=TransformedTargetRegressor(regressor=leaf,transformer=StandardScaler())
  if kind==7:leaf=FrozenEstimator(leaf.fit(x[:14],clean[:14,0] if rank==0 else clean[:14]))
  return leaf
 guards={}
 for mode in ['missing_min','transformer','weight_length']:
  try:
   leaf=ridge() if mode!='transformer' else StandardScaler()
   base=RANSACRegressor(estimator=leaf,min_samples=None if mode=='missing_min' else 8,residual_threshold=.35,random_state=0)
   base.fit(x,linear[:,0],**({'fit_weight':np.ones(2)} if mode=='weight_length' else {}))
  except (ValueError,TypeError,AttributeError) as error:guards[mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards;maximum=0.
 for kind in range(9):
  forms=[(1,0)] if kind==8 else [(1,0),(1,1)] if kind==6 else [(1,0),(1,1),(2,1)]
  for (outputs,rank),storage,seed,weighted,profile in itertools.product(forms,range(3),[0,42],([0] if kind in [7,8] else range(2)),([0] if kind==8 else range(2))):
   clean=np.exp(.3*x[:,0]-.2*x[:,2])[:,None] if kind==6 else linear[:,:outputs].copy();y=clean.copy();y[4::5]+=6
   prototype=model(kind,outputs,rank,clean)
   if profile:
    prototype.fit(x[:14],clean[:14,0] if rank==0 else clean[:14]);before=prototype.predict(x)
   base=RANSACRegressor(estimator=prototype,min_samples=.3 if profile else 8,max_trials=60,residual_threshold=.35,random_state=seed,**(dict(is_data_valid=lambda xx,yy:np.mean(xx.toarray()[:,0] if sparse.issparse(xx) else xx[:,0])<.4,is_model_valid=lambda mm,xx,yy:np.mean(xx.toarray()[:,1] if sparse.issparse(xx) else xx[:,1])<.15) if profile else {}))
   stored=x if storage==0 else sparse.csr_matrix(x) if storage==1 else sparse.csc_matrix(x);target=y[:,0] if rank==0 else y
   name=f'kind{kind}_outputs{outputs}_rank{rank}_storage{storage}_seed{seed}_weighted{weighted}_profile{profile}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
   source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,kind,outputs,rank,storage,seed,weighted,profile]))+'\n')
   with source.open('a') as f:np.savetxt(f,np.column_stack([x,y,clean,w]))
   try:
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');base.fit(stored,target,**({'fit_weight':w} if weighted else {}));prediction=base.predict(stored);score=base.score(stored,target)
     if kind==8:weighted_score=base.estimator_.score(stored,target,sample_weight=w)
     else:
      with sklearn.config_context(enable_metadata_routing=False):weighted_score=base.estimator_.score(stored,target,sample_weight=w)
   except ValueError as error:
    if 'valid consensus' not in str(error):raise
    (folder/'source_error.txt').write_text(type(error).__name__+': '+str(error))
    proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);output=proc.stdout+proc.stderr;(folder/'actual.txt').write_text(output)
    assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
    report['cases'].append(dict(name=name,status='rejected',source_error=str(error)));save();continue
   parts=[base.inlier_mask_.astype(int),[base.n_trials_,base.n_skips_no_inliers_,base.n_skips_invalid_data_,base.n_skips_invalid_model_,11 if profile else 8,3,outputs],prediction,[score,weighted_score]]
   if profile:
    after=prototype.predict(x);np.testing.assert_array_equal(before,after);parts.extend([before,after])
   expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts])
   np.savetxt(folder/'source.txt',expected);proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);(folder/'actual.txt').write_text(proc.stdout+proc.stderr)
   assert proc.returncode==0,(name,proc.stdout,proc.stderr)
   actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
   error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error)
   np.testing.assert_array_equal(actual[:43],expected[:43]);np.testing.assert_allclose(actual[43:],expected[43:],rtol=2e-8,atol=2e-9,err_msg=name)
   report['cases'].append(dict(name=name,status='accepted',maximum_absolute_error=error,warnings=[str(v.message) for v in caught]));save()
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),accepted_cases=sum(c['status']=='accepted' for c in report['cases']),rejected_cases=sum(c['status']=='rejected' for c in report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} configured RANSAC cases PASS; max error {maximum:.3g}',flush=True)
if __name__=='__main__':main()
