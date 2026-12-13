"""Direct RANSAC RandomForest/ExtraTrees bases versus raw sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np,sklearn
from scipy import sparse
from sklearn.linear_model import RANSACRegressor
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
import sklearn.tree._tree as source_tree
import sklearn.tree._splitter as source_splitter
import sklearn.tree._criterion as source_criterion
import sklearn.tree._partitioner as source_partitioner
import sklearn.utils._random as source_sampling
import numpy.random.mtrand as source_random

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False);a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={},source_acceptances={},rtol=3e-8,atol=3e-8);maximum=0.
 for obj in [RANSACRegressor,RandomForestRegressor,ExtraTreesRegressor]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 for module in [source_tree,source_splitter,source_criterion,source_partitioner,source_sampling,source_random]:
  path=module.__file__;report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 gx=np.sin(.31*np.arange(1,26)[:,None]*np.arange(1,4)[None,:]);gy=.7*gx[:,0]-.2*gx[:,2]+.5
 constructors=[RandomForestRegressor,ExtraTreesRegressor]
 modes=['missing_min','weight_length','query_width','query_nan_tail','dense_nan_fit','dense_nan_query','csr_nan_query','bad_seed_override','outer_bad_seed']
 for kind,mode in itertools.product(range(2),modes):
  prototype=constructors[kind](n_estimators=3,random_state=-1 if mode=='bad_seed_override'else 73)
  xx=gx.copy();query=gx.copy()
  if mode=='dense_nan_fit':xx[3,1]=np.nan
  if mode in ['dense_nan_query','csr_nan_query']:query[3,1]=np.nan
  base=RANSACRegressor(estimator=prototype,min_samples=None if mode=='missing_min'else 8,residual_threshold=10,max_trials=1,random_state=-1 if mode=='outer_bad_seed'else 0)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');base.fit(sparse.csr_matrix(xx) if mode=='query_nan_tail'else xx,gy,**({'sample_weight':np.ones(2)}if mode=='weight_length'else {}))
    if mode=='query_width':query=query[:,:2]
    if mode=='query_nan_tail':
     query=sparse.csc_matrix(query);query.data=np.append(query.data,np.nan);query.indices=np.append(query.indices,0).astype(np.int32)
    if mode=='csr_nan_query':query=sparse.csr_matrix(query)
    values=base.predict(query)
  except (ValueError,TypeError)as error:report['source_guards'][str(kind)+'_'+mode]=dict(type=type(error).__name__,message=str(error))
  else:report['source_acceptances'][str(kind)+'_'+mode]=values.tolist()
 rng=np.random.RandomState(929);x=rng.normal(size=(36,3));noise=rng.normal(scale=.006,size=(36,2));w=1+.1*(np.arange(36)%5)
 for kind,form,storage,seed,weighted,profile in itertools.product(range(2),range(3),range(3),[0,42],range(3),range(4)):
  outputs=2 if form==2 else 1;rank=0 if form==0 else 1
  clean=np.column_stack([.7*x[:,0]-.25*x[:,1]+.3*x[:,2],.3*x[:,0]+.5*x[:,1]-.2*x[:,2]])+noise
  clean+=2.5 if profile==2 else .5
  clean=clean[:,:outputs];y=clean.copy();y[4::5]+=3.5;target=y[:,0] if rank==0 else y
  weights=w.copy()
  if weighted==2:weights[::7]*=-.25
  ctor=RandomForestRegressor if kind==0 else ExtraTreesRegressor
  params=dict(n_estimators=3,max_depth=3,random_state=73)
  if profile==1:params.update(n_estimators=4,criterion='absolute_error',min_samples_leaf=2,max_leaf_nodes=7,min_impurity_decrease=.0001,ccp_alpha=.002,max_features=.67,bootstrap=True,max_samples=.7,oob_score=True)
  if profile==2:params.update(n_estimators=4,criterion='poisson',max_depth=4,min_weight_fraction_leaf=.03,ccp_alpha=.001,min_samples_leaf=.12,min_samples_split=.3,max_features='sqrt',bootstrap=False,warm_start=True)
  if profile==3:params.update(n_estimators=5,criterion='friedman_mse',max_depth=4,max_leaf_nodes=9,monotonic_cst=[1,0,0],bootstrap=True,max_samples=.8,oob_score=True,warm_start=True)
  prototype=ctor(**params);prefit=profile!=0 and not(profile==3 and outputs>1)
  if prefit:
   with warnings.catch_warnings():warnings.simplefilter('ignore');prototype.fit(x[:14],1.3*clean[:14])
   before=prototype.predict(x)
  trace=[]
  def valid_data(xx,yy):
   values=xx.toarray() if sparse.issparse(xx) else xx;trace.extend(values[:,0].tolist())
   return bool(np.mean(values[:,0])<.4) if profile else True
  base=RANSACRegressor(estimator=prototype,min_samples=.3 if profile else 8,max_trials=60,residual_threshold=.35,random_state=seed,is_data_valid=valid_data,is_model_valid=(lambda mm,xx,yy:np.mean(xx.toarray()[:,1] if sparse.issparse(xx) else xx[:,1])<.15) if profile else None)
  stored=x if storage==0 else sparse.csr_matrix(x) if storage==1 else sparse.csc_matrix(x)
  name=f'kind{kind}_form{form}_storage{storage}_seed{seed}_weighted{weighted}_profile{profile}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
  source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,kind,rank,outputs,storage,seed,weighted,profile]))+'\n')
  with source.open('a') as f:np.savetxt(f,np.column_stack([x,y,clean,weights]))
  source_error=None
  try:
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');base.fit(stored,target,**({'sample_weight':weights} if weighted else {}));prediction=base.predict(stored);score=base.score(stored,target);weighted_score=base.estimator_.score(stored,target,sample_weight=weights)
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
  if prefit:
   after=prototype.predict(x);np.testing.assert_array_equal(before,after);parts.extend([before,after])
  if outputs==1:parts.append(prediction)
  seed_offset=sum(np.asarray(v).size for v in parts);fitted=base.estimator_;seeds=[t.random_state for t in fitted.estimators_]
  oob=np.asarray(getattr(fitted,'oob_prediction_',np.empty((0,0))))
  if oob.size:oob=oob.reshape(-1,outputs)
  parts.extend([[len(seeds),*seeds],fitted.feature_importances_,list(oob.shape),[getattr(fitted,'oob_score_',0.)],oob])
  expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
  assert proc.returncode==0,(name,output)
  actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
  np.testing.assert_array_equal(actual[seed_offset:seed_offset+len(seeds)+1],expected[seed_offset:seed_offset+len(seeds)+1],err_msg=name+' estimator seeds')
  error=float(np.max(abs(actual[np.isfinite(expected)]-expected[np.isfinite(expected)]),initial=0));maximum=max(maximum,error);np.testing.assert_array_equal(actual[:43],expected[:43]);np.testing.assert_allclose(actual[43:],expected[43:],rtol=3e-8,atol=3e-8,err_msg=name)
  report['cases'].append(dict(name=name,status='accepted',maximum_absolute_error=error,trace_values=len(trace),warnings=[str(v.message) for v in caught]));save()
 assert len(report['cases'])==432
 assert len(report['source_guards'])==10 and len(report['source_acceptances'])==8
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),accepted_cases=sum(c['status']=='accepted'for c in report['cases']),rejected_cases=sum(c['status']=='rejected'for c in report['cases']),maximum_absolute_error=maximum);save();print(f"{len(report['cases'])} forest RANSAC cases PASS; max error {maximum:.3g}",flush=True)

if __name__=='__main__':main()
