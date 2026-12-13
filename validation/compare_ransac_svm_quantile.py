"""Direct RANSAC SVM and quantile integration versus raw sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.linear_model import RANSACRegressor,QuantileRegressor
from sklearn.svm import SVR,NuSVR,LinearSVR


def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--raw-driver',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False);a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={},source_acceptances={},rtol=3e-8,atol=3e-8);maximum=0.
 for obj in [RANSACRegressor,SVR,NuSVR,LinearSVR,QuantileRegressor]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 gx=np.sin(.31*np.arange(1,26)[:,None]*np.arange(1,4)[None,:]);gy=.7*gx[:,0]-.2*gx[:,2]+.5
 constructors=[SVR,NuSVR,LinearSVR,QuantileRegressor]
 for kind,mode in itertools.product(range(4),['missing_min','weight_length','query_width','query_nan_tail']):
  prototype=constructors[kind]()
  base=RANSACRegressor(estimator=prototype,min_samples=None if mode=='missing_min' else 8,residual_threshold=10,max_trials=1,random_state=0)
  try:
   base.fit(sparse.csr_matrix(gx) if mode=='query_nan_tail' else gx,gy,**({'sample_weight':np.ones(2)} if mode=='weight_length' else {}))
   if mode=='query_width':base.predict(gx[:,:2])
   if mode=='query_nan_tail':
    query=sparse.csc_matrix(gx);query.data=np.append(query.data,np.nan);query.indices=np.append(query.indices,0).astype(np.int32);values=base.predict(query)
    report['source_acceptances'][str(kind)+'_'+mode]=values.tolist();continue
  except (ValueError,TypeError) as error:report['source_guards'][str(kind)+'_'+mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError((kind,mode,'Source unexpectedly accepted'))
 rng=np.random.RandomState(927);x=rng.normal(size=(36,3));noise=rng.normal(scale=.006,size=(36,2));w=1+.1*(np.arange(36)%5)
 for kind,form,storage,seed,weighted,profile in itertools.product(range(4),range(3),range(3),[0,42],range(2),range(3)):
  outputs=2 if form==2 else 1;rank=0 if form==0 else 1
  clean=np.column_stack([.7*x[:,0]-.25*x[:,1]+.3*x[:,2],.3*x[:,0]+.5*x[:,1]-.2*x[:,2]])+noise
  if profile!=1:clean+=.5
  clean=clean[:,:outputs];y=clean.copy();y[4::5]+=3.5;target=y[:,0] if rank==0 else y
  if kind in [0,1]:
   options=dict(C=2,gamma=.7,tol=1e-8,kernel=['rbf','linear','poly'][profile],shrinking=profile!=1,degree=2,coef0=.2 if profile==2 else 0)
   prototype=SVR(epsilon=.05,**options) if kind==0 else NuSVR(nu=.5,**options)
  elif kind==2:prototype=LinearSVR(C=2,epsilon=.05,random_state=123,tol=1e-8,max_iter=2000 if profile==0 else 3,fit_intercept=profile!=1,loss='epsilon_insensitive' if profile==0 else 'squared_epsilon_insensitive',dual='auto' if profile==1 else True)
  else:prototype=QuantileRegressor(alpha=.02,quantile=[.5,.37,.7][profile],fit_intercept=profile!=1)
  if profile!=0:
   with warnings.catch_warnings():warnings.simplefilter('ignore');prototype.fit(x[:14],1.3*clean[:14,0])
   before=prototype.predict(x)
  trace=[]
  def valid_data(xx,yy):
   values=xx.toarray() if sparse.issparse(xx) else xx;trace.extend(values[:,0].tolist())
   return bool(np.mean(values[:,0])<.4) if profile else True
  base=RANSACRegressor(estimator=prototype,min_samples=.3 if profile else 8,max_trials=60,residual_threshold=.35,random_state=seed,is_data_valid=valid_data,is_model_valid=(lambda mm,xx,yy:np.mean(xx.toarray()[:,1] if sparse.issparse(xx) else xx[:,1])<.15) if profile else None)
  stored=x if storage==0 else sparse.csr_matrix(x) if storage==1 else sparse.csc_matrix(x)
  name=f'kind{kind}_form{form}_storage{storage}_seed{seed}_weighted{weighted}_profile{profile}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
  source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,kind,rank,outputs,storage,seed,weighted,profile]))+'\n')
  with source.open('a') as f:np.savetxt(f,np.column_stack([x,y,clean,w]))
  source_error=None
  try:
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');base.fit(stored,target,**({'sample_weight':w} if weighted else {}));prediction=base.predict(stored);score=base.score(stored,target);weighted_score=base.estimator_.score(stored,target,sample_weight=w)
  except (ValueError,TypeError) as error:source_error=type(error).__name__+': '+str(error)
  np.savetxt(folder/'source_trace.txt',trace)
  native_trace=Path(str(source)+'.trace')
  if native_trace.exists():native_trace.unlink()
  proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);output=proc.stdout+proc.stderr;(folder/'actual.txt').write_text(output)
  actual_trace=np.loadtxt(native_trace,ndmin=1) if native_trace.exists() else np.array([])
  np.testing.assert_array_equal(actual_trace,np.asarray(trace),err_msg=name+' trial subsets/shared stream')
  if source_error:
   (folder/'source_error.txt').write_text(source_error)
   assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
   report['cases'].append(dict(name=name,status='rejected',source_error=source_error,trace_values=len(trace)));save();continue
  parts=[base.inlier_mask_.astype(int),[base.n_trials_,base.n_skips_no_inliers_,base.n_skips_invalid_data_,base.n_skips_invalid_model_,11 if profile else 8,3,outputs],prediction,[score,weighted_score]]
  if profile:
   after=prototype.predict(x);np.testing.assert_array_equal(before,after);parts.extend([before,after])
  if outputs==1:parts.append(prediction)
  expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
  assert proc.returncode==0,(name,output)
  actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
  error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error);np.testing.assert_array_equal(actual[:43],expected[:43]);np.testing.assert_allclose(actual[43:],expected[43:],rtol=3e-8,atol=3e-8,err_msg=name)
  report['cases'].append(dict(name=name,status='accepted',maximum_absolute_error=error,trace_values=len(trace),warnings=[str(v.message) for v in caught]));save()
 report['raw_cases']=[]
 for dual,storage,weighted in itertools.product(range(2),range(2),range(2)):
  name=f'raw_dual{dual}_storage{storage}_weighted{weighted}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
  py=.7*x[:,0]-.25*x[:,1]+.5
  source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,dual,storage,weighted]))+'\n')
  with source.open('a') as f:np.savetxt(f,np.column_stack([x,py,w]))
  stream=np.random.RandomState(41);stream.randint(0,2147483647,size=5);parts=[]
  for sequence in range(2):
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');base=LinearSVR(C=2,epsilon=.05,tol=1e-8,max_iter=3,loss='squared_epsilon_insensitive',dual=bool(dual),random_state=stream).fit(sparse.csr_matrix(x) if storage else x,py,sample_weight=w if weighted else None)
   parts.extend([base.coef_,np.atleast_1d(base.intercept_),[base.n_iter_]])
  tail=stream.randint(0,2147483647,size=4);parts.append(tail);expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
  proc=subprocess.run([str(a.raw_driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=60);(folder/'actual.txt').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');np.testing.assert_allclose(actual[:-4],expected[:-4],rtol=3e-8,atol=3e-8,err_msg=name);np.testing.assert_array_equal(actual[-4:],tail,err_msg=name+' continued RNG tail')
  report['raw_cases'].append(dict(name=name,maximum_absolute_error=float(np.max(abs(actual-expected),initial=0))))
 assert len(report['raw_cases'])==8
 assert len(report['cases'])==432
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),accepted_cases=sum(c['status']=='accepted' for c in report['cases']),rejected_cases=sum(c['status']=='rejected' for c in report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} SVM/quantile RANSAC cases PASS; max error {maximum:.3g}',flush=True)

if __name__=='__main__':main()
