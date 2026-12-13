"""Direct scalar RANSAC bases against raw sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.linear_model import RANSACRegressor,BayesianRidge,ARDRegression,HuberRegressor,TweedieRegressor,PoissonRegressor,GammaRegressor


def constructor(kind,profile):
 solver='newton-cholesky' if profile>=2 else 'lbfgs';profile=profile%2
 if kind==0:
  base=BayesianRidge(tol=1e-8)
  if profile:base.set_params(alpha_1=.003,alpha_2=.002,lambda_1=.004,lambda_2=.001,alpha_init=.7,lambda_init=.3,compute_score=True)
 elif kind==1:
  base=ARDRegression(tol=1e-8)
  if profile:base.set_params(alpha_1=.003,alpha_2=.002,lambda_1=.004,lambda_2=.001,threshold_lambda=1000,compute_score=True)
 elif kind==2:base=HuberRegressor(tol=1e-9,max_iter=300,epsilon=1.5,alpha=.03,warm_start=bool(profile))
 else:
  base=([TweedieRegressor(power=1.5,link='log'),PoissonRegressor(),GammaRegressor()][kind-3])
  base.set_params(alpha=.03,tol=1e-10,max_iter=400,warm_start=bool(profile),solver=solver)
 return base.set_params(fit_intercept=not profile)


def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False);a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={},rtol=3e-8,atol=3e-8);maximum=0.
 for obj in [RANSACRegressor,BayesianRidge,ARDRegression,HuberRegressor,TweedieRegressor,PoissonRegressor,GammaRegressor]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 gx=np.sin(.31*np.arange(1,37)[:,None]*np.arange(1,4)[None,:]);gy=np.exp(.15*gx[:,0]-.1*gx[:,2])+1
 guards=[(kind,mode) for kind in range(6) for mode in ['missing_min','query_width','query_nan_tail']]+[(0,'sparse'),(1,'sparse'),(1,'ard_weight')]
 for kind,mode in guards:
  base=RANSACRegressor(estimator=constructor(kind,0),min_samples=None if mode=='missing_min' else 8,residual_threshold=10,max_trials=1,random_state=0)
  try:
   base.fit(sparse.csr_matrix(gx) if mode=='sparse' else gx,gy,**({'sample_weight':np.ones(36)} if mode=='ard_weight' else {}))
   if mode=='query_width':base.predict(gx[:,:2])
   if mode=='query_nan_tail':
    query=sparse.csc_matrix(gx);query.data=np.append(query.data,np.nan);query.indices=np.append(query.indices,0).astype(np.int32);base.predict(query)
  except (ValueError,TypeError) as error:report['source_guards'][str(kind)+'_'+mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError((kind,mode,'Source unexpectedly accepted'))
 rng=np.random.RandomState(918);x=rng.normal(size=(36,3));noise=rng.normal(scale=.004,size=36);w=1+.1*(np.arange(36)%5)
 for kind,form,storage,seed,weighted,profile in [(k,f,s,r,w,p) for k in range(6) for f,s,r,w,p in itertools.product(range(3),range(3),[0,42],range(2),range(4) if k>=3 else range(2))]:
  variant=profile%2
  clean=(.4*x[:,0]-.25*x[:,2]+(.5 if variant==0 else 0)) if kind<3 else np.exp(.25*x[:,0]-.15*x[:,2]+(.15 if variant==0 else 0))
  clean=clean+noise;outputs=2 if form==2 else 1;rank=0 if form==0 else 1
  clean=np.column_stack([clean,.8*clean+.1])[:,:outputs];y=clean.copy();y[4::5]+=3.5;target=y[:,0] if rank==0 else y
  prototype=constructor(kind,profile)
  if variant:prototype.fit(x[:14],1.3*clean[:14,0]);before=prototype.predict(x)
  base=RANSACRegressor(estimator=prototype,min_samples=.3 if variant else 8,max_trials=60,residual_threshold=.18,random_state=seed,**(dict(is_data_valid=lambda xx,yy:np.mean(xx.toarray()[:,0] if sparse.issparse(xx) else xx[:,0])<.4,is_model_valid=lambda mm,xx,yy:np.mean(xx.toarray()[:,1] if sparse.issparse(xx) else xx[:,1])<.15) if variant else {}))
  stored=x if storage==0 else sparse.csr_matrix(x) if storage==1 else sparse.csc_matrix(x)
  name=f'kind{kind}_form{form}_storage{storage}_seed{seed}_weighted{weighted}_profile{profile}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
  source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,kind,rank,outputs,storage,seed,weighted,profile]))+'\n')
  with source.open('a') as f:np.savetxt(f,np.column_stack([x,y,clean,w]))
  try:
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');base.fit(stored,target,**({'sample_weight':w} if weighted else {}));prediction=base.predict(stored);score=base.score(stored,target);weighted_score=base.estimator_.score(stored,target,sample_weight=w)
  except (ValueError,TypeError) as error:
   (folder/'source_error.txt').write_text(type(error).__name__+': '+str(error))
   proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);output=proc.stdout+proc.stderr;(folder/'actual.txt').write_text(output)
   assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
   report['cases'].append(dict(name=name,status='rejected',source_error=str(error)));save();continue
  parts=[base.inlier_mask_.astype(int),[base.n_trials_,base.n_skips_no_inliers_,base.n_skips_invalid_data_,base.n_skips_invalid_model_,11 if variant else 8,3,outputs],prediction,[score,weighted_score],base.estimator_.coef_,[base.estimator_.intercept_],prediction]
  if variant:
   after=prototype.predict(x);np.testing.assert_array_equal(before,after);parts.extend([before,after])
  expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
  proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);(folder/'actual.txt').write_text(proc.stdout+proc.stderr)
  assert proc.returncode==0,(name,proc.stdout,proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
  error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error);np.testing.assert_array_equal(actual[:43],expected[:43]);np.testing.assert_allclose(actual[43:],expected[43:],rtol=3e-8,atol=3e-8,err_msg=name)
  report['cases'].append(dict(name=name,status='accepted',maximum_absolute_error=error,warnings=[str(v.message) for v in caught]));save()
 assert len(report['cases'])==648
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),accepted_cases=sum(c['status']=='accepted' for c in report['cases']),rejected_cases=sum(c['status']=='rejected' for c in report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} direct RANSAC base cases PASS; max error {maximum:.3g}',flush=True)

if __name__=='__main__':main()
