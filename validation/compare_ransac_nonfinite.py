"""RANSAC estimator-owned nonfinite validation versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.linear_model import RANSACRegressor,Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor

def repair(values):
 if sparse.issparse(values):
  result=values.copy();result.data=np.nan_to_num(result.data,nan=0,posinf=0,neginf=0);return result
 return np.nan_to_num(values,nan=0,posinf=0,neginf=0)

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';a.output_dir.mkdir(exist_ok=True,parents=True)
 report=dict(status='running',cases=[],source_inputs={},source_guards={});maximum=0.
 for obj in [RANSACRegressor,Ridge,Pipeline,StandardScaler,FunctionTransformer,DecisionTreeRegressor,DummyRegressor]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 sklearn.set_config(enable_metadata_routing=False)
 gx=np.arange(108.,dtype=float).reshape(36,3);gy=np.arange(36.,dtype=float)
 for mode in ['target_nan','weight_nan','empty_rows','empty_cols','length']:
  xx=gx.copy();yy=gy.copy();params={}
  if mode=='target_nan':yy[0]=np.nan
  if mode=='weight_nan':
   ww=np.ones(36);ww[0]=np.nan;params['sample_weight']=ww
  if mode=='empty_rows':xx=xx[:0];yy=yy[:0]
  if mode=='empty_cols':xx=xx[:,:0]
  if mode=='length':xx=xx[:35]
  try:RANSACRegressor(min_samples=8,random_state=0).fit(xx,yy,**params)
  except (ValueError,TypeError) as error:report['source_guards'][mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 for base_name,method in itertools.product(['ols','ridge'],['predict','predict_matrix','score','score_matrix']):
  mode=base_name+'_csc_'+method
  model=RANSACRegressor(estimator=Ridge() if base_name=='ridge' else None,min_samples=8,random_state=0).fit(gx,gy)
  query=sparse.csc_matrix(gx);query.data=np.append(query.data,np.nan);query.indices=np.append(query.indices,0).astype(np.int32)
  try:
   if method.startswith('predict'):model.predict(query)
   else:model.score(query,gy[:,None] if method.endswith('_matrix') else gy)
  except (ValueError,TypeError) as error:report['source_guards'][mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 rng=np.random.RandomState(913);raw=rng.normal(size=(36,3));truth=np.column_stack([2*raw[:,0]-raw[:,1]+1,-.6*raw[:,0]+raw[:,2]+.5]);truth+=rng.normal(scale=.004,size=truth.shape);truth[4::5]+=6;w=1+.1*(np.arange(36)%5)
 for kind in range(5):
  for outputs,data,storage,seed,weighted,callback,phase in itertools.product(([1,2] if kind in [0,1] else [1]),[1,2,3],range(3),[0,42],range(2),range(2),range(2)):
   sklearn.set_config(enable_metadata_routing=kind!=4)
   bad=raw.copy()
   if data in [1,3]:bad[::7,1]=np.nan
   if data in [2,3]:bad[1::9,0]=np.inf;bad[2::11,2]=-np.inf
   train=bad if phase==0 else raw;query=bad;y=truth[:,:outputs];target=y[:,0] if outputs==1 else y
   leaf=None
   if kind==0:leaf=DecisionTreeRegressor(max_depth=3,random_state=7)
   if kind in [1,3]:leaf=Ridge(alpha=.05,solver='lsqr',tol=1e-12)
   if kind==2:leaf=DummyRegressor()
   if leaf is not None:
    leaf.set_fit_request(sample_weight='fit_weight');leaf.set_score_request(sample_weight=True)
    prefix=StandardScaler(with_mean=False).set_fit_request(sample_weight=False) if kind in [0,3] else FunctionTransformer(repair if kind==1 else None,accept_sparse=True)
    leaf=Pipeline([('feature',prefix),('reg',leaf)])
   model=RANSACRegressor(estimator=leaf,min_samples=8,max_trials=80,residual_threshold=.35,random_state=seed,is_data_valid=(lambda xx,yy:np.all(np.isfinite(xx.toarray() if sparse.issparse(xx) else xx))) if callback else None)
   wrap=lambda xx:xx if storage==0 else sparse.csr_matrix(xx) if storage==1 else sparse.csc_matrix(xx)
   x,q=wrap(train),wrap(query);name=f'kind{kind}_outputs{outputs}_data{data}_storage{storage}_seed{seed}_weighted{weighted}_callback{callback}_phase{phase}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
   source=folder/'input.txt';source.write_text(' '.join(map(str,[36,3,kind,outputs,storage,seed,weighted,callback]))+'\n')
   with source.open('a') as f:np.savetxt(f,np.column_stack([train,query,y,w]))
   stage='fit';fit_header=None
   try:
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');model.fit(x,target,**({('sample_weight' if kind==4 else 'fit_weight'):w} if weighted else {}))
     fit_header=np.concatenate([model.inlier_mask_.astype(int),[model.n_trials_,model.n_skips_no_inliers_,model.n_skips_invalid_data_,model.n_skips_invalid_model_,8,3,outputs]])
     stage='query';prediction=model.predict(q);score=model.score(q,target)
     with sklearn.config_context(enable_metadata_routing=False):weighted_score=model.estimator_.score(q,target,sample_weight=w)
   except (ValueError,TypeError) as error:
    (folder/'source_error.txt').write_text(stage+': '+type(error).__name__+': '+str(error))
    proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);output=proc.stdout+proc.stderr;(folder/'actual.txt').write_text(output)
    assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
    if stage=='query':
     actual=np.fromstring(proc.stdout.split('fscikit-learn:')[0],sep=' ');np.testing.assert_array_equal(actual,fit_header,err_msg=name)
    report['cases'].append(dict(name=name,status='rejected',stage=stage,source_error=str(error)));save();continue
   parts=[fit_header,prediction,[score,weighted_score]]
   if outputs==1:parts.append(prediction)
   expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);np.savetxt(folder/'source.txt',expected)
   proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=180);(folder/'actual.txt').write_text(proc.stdout+proc.stderr)
   assert proc.returncode==0,(name,proc.stdout,proc.stderr)
   actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
   error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error);np.testing.assert_array_equal(actual[:43],expected[:43]);np.testing.assert_allclose(actual[43:],expected[43:],rtol=2e-8,atol=2e-9,err_msg=name)
   report['cases'].append(dict(name=name,status='accepted',maximum_absolute_error=error));save()
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),accepted_cases=sum(c['status']=='accepted' for c in report['cases']),rejected_cases=sum(c['status']=='rejected' for c in report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} nonfinite RANSAC cases PASS; max error {maximum:.3g}',flush=True)
if __name__=='__main__':main()
