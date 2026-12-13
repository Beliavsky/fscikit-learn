"""Frozen learned-attribute delegation against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess
import numpy as np
import sklearn
from scipy import sparse
from sklearn.frozen import FrozenEstimator
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances
from sklearn.linear_model import Ridge,Lasso,LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False)
 a.output_dir.mkdir(exist_ok=True,parents=True)
 rng=np.random.RandomState(941);x=rng.normal(size=(36,5));truth=np.column_stack([2*x[:,0]-3*x[:,2]+.1*np.sin(np.arange(36)),x[:,1]+2*x[:,4]+.05*np.cos(np.arange(36))]);w=1+.1*(np.arange(36)%5)
 report=dict(status='running',cases=[],source_inputs={},source_guards={})
 for obj in [FrozenEstimator,SelectFromModel,_get_feature_importances,Ridge,Lasso,LinearSVC,DecisionTreeRegressor,Pipeline,StandardScaler,TransformedTargetRegressor,LogisticRegression]:
  name=inspect.getsourcefile(obj);report['source_inputs'][name]=hashlib.sha256(Path(name).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for mode in ['unfitted','empty','unknown','double_leaf','bare_path','auto_pipeline','auto_target','nan','auto_path','callback_path','target_auto','target_callback','pipeline_auto','pipeline_callback']:
  try:
   leaf=Ridge().fit(x,truth[:,0]);base=leaf;getter='auto'
   if mode=='unfitted':base=Ridge()
   if mode=='auto_path':getter='estimator.auto'
   if mode=='callback_path':getter='estimator.callback'
   if mode=='empty':getter='estimator.'
   if mode=='unknown':getter='unknown'
   if mode=='double_leaf':getter='estimator.estimator.coef_'
   if mode=='bare_path':getter='estimator.coef_'
   if mode in ['auto_pipeline','pipeline_auto','pipeline_callback']:base=Pipeline([('reg',Ridge())]).fit(x,truth[:,0])
   if mode=='pipeline_auto':getter='named_steps.reg.auto'
   if mode=='pipeline_callback':getter='named_steps.reg.callback'
   if mode in ['auto_target','target_auto','target_callback']:base=TransformedTargetRegressor(regressor=Ridge()).fit(x,truth[:,0])
   if mode=='target_auto':getter='regressor_.auto'
   if mode=='target_callback':getter='regressor_.callback'
   model=SelectFromModel(base if mode=='bare_path' else FrozenEstimator(base),importance_getter=getter).fit(x,truth[:,0]);model.get_support()
   if mode=='nan':
    query=x.copy();query[0,0]=np.nan;model.transform(query)
  except (ValueError,AttributeError,TypeError) as error:report['source_guards'][mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' unexpectedly accepted')
 maximum=0.
 for kind in range(7):
  for outputs in ([1,2] if kind in [0,2,4,5] else [1]):
   y=truth[:,:outputs].copy()
   if kind in [3,6]:y[:,0]=(truth[:,0]>0).astype(int)
   if kind==0:base=Ridge(alpha=.7,solver='lsqr',tol=1e-12)
   if kind==1:base=Lasso(alpha=.04,tol=1e-12,max_iter=10000)
   if kind==2:base=DecisionTreeRegressor(max_depth=3,random_state=7)
   if kind==3:base=LinearSVC(dual=False,penalty='l1',tol=1e-11,max_iter=10000,random_state=0)
   if kind==4:base=Pipeline([('scale',StandardScaler(with_mean=False)),('reg',Ridge(alpha=.7,solver='lsqr',tol=1e-12))])
   if kind==5:base=TransformedTargetRegressor(regressor=Ridge(alpha=.7,solver='lsqr',tol=1e-12),transformer=StandardScaler())
   if kind==6:base=LogisticRegression(solver='liblinear',penalty='l1',tol=1e-11,max_iter=10000,random_state=0)
   target=y[:,0] if outputs==1 else y
   base.fit(x,target,**({'reg__sample_weight':w} if kind==4 else {'sample_weight':w}))
   before=base.predict(x)
   for prefit,depth,storage,threshold in itertools.product(range(2),[1,2],range(3),range(2)):
    for path_mode in range(3 if depth==2 else 2):
     wrapped=FrozenEstimator(base)
     if depth==2:wrapped=FrozenEstimator(wrapped)
     getter='feature_importances_' if kind==2 else 'named_steps.reg.coef_' if kind==4 else 'regressor_.coef_' if kind==5 else 'coef_'
     if path_mode==0 and kind not in [4,5]:getter='auto'
     if path_mode: getter='estimator.'*path_mode+getter
     model=SelectFromModel(wrapped,prefit=bool(prefit),importance_getter=getter,threshold='1.2*mean' if threshold else None,max_features=3,norm_order=-2)
     design=x[:1,:3] if prefit else x
     stored=design if storage==0 else sparse.csr_matrix(design) if storage==1 else sparse.csc_matrix(design)
     if prefit:model.fit(stored)
     else:model.fit(stored,-y[:,0],sample_weight=w)
     support=model.get_support();z=model.transform(x);zs=model.transform(sparse.csr_matrix(x)).toarray();inverse=model.inverse_transform(z)
     importance=_get_feature_importances(model.estimator_,getter,transform_func='norm',norm_order=-2)
     expected=np.concatenate([support.astype(int),[model.n_features_in_,model.max_features_],importance,[model.threshold_],_get_feature_importances(model.estimator_,getter,transform_func='square'),z.ravel(order='F'),zs.ravel(order='F'),inverse.ravel(order='F'),np.asarray(before).ravel(order='F'),np.asarray(base.predict(x)).ravel(order='F')])
     name=f'kind{kind}_outputs{outputs}_prefit{prefit}_depth{depth}_path{path_mode}_storage{storage}_threshold{threshold}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
     source=folder/'input.txt';source.write_text(' '.join(map(str,[36,5,kind,outputs,prefit,depth,path_mode,storage,threshold]))+'\n');
     with source.open('a') as f:np.savetxt(f,np.column_stack([x,y,w]))
     proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=60);(folder/'actual.txt').write_text(proc.stdout+proc.stderr);np.savetxt(folder/'source.txt',expected)
     assert proc.returncode==0,(name,proc.stderr)
     actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
     error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error)
     np.testing.assert_allclose(actual,expected,rtol=2e-8,atol=2e-9,err_msg=name)
     np.testing.assert_array_equal(actual[:7],expected[:7]);np.testing.assert_array_equal(base.predict(x),before)
     report['cases'].append(dict(name=name,maximum_absolute_error=error));save()
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} frozen importance configurations PASS; max error {maximum:.3g}',flush=True)
if __name__=='__main__':main()
