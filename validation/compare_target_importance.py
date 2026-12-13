"""Fitted TransformedTargetRegressor importance paths vs raw sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_selection import SelectFromModel,RFE,RFECV
from sklearn.feature_selection._base import _get_feature_importances
from sklearn.model_selection import KFold
from sklearn.metrics import get_scorer

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=True);a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(819);x=rng.normal(size=(36,5));truth=np.column_stack([np.exp(.4*x[:,0]-.3*x[:,2])+.05*(1+np.sin(np.arange(36))),np.exp(.3*x[:,1]-.2*x[:,4])+.04*(1+np.cos(np.arange(36)))])
 w=1+np.arange(36)%5*.1
 report=dict(status='running',metadata_routing=True,cases=[],source_inputs={},weighted_rfe_score_adapter='direct fitted-estimator score with routing disabled')
 for obj in [Pipeline,StandardScaler,Ridge,TransformedTargetRegressor,SelectFromModel,RFE,RFECV,_get_feature_importances,KFold,get_scorer]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 for mode in ['auto_model','auto_recursive','attribute','empty_path','unfitted','feature_transform','weights','nan','double_path','recursive_double_path','bare_path','recursive_bare_path']:
  try:
   leaf=Ridge(solver='lsqr',tol=1e-12).set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
   target=TransformedTargetRegressor(regressor=leaf,transformer=StandardScaler())
   getter={'auto_model':'auto','attribute':'regressor_.feature_importances_','empty_path':'regressor_.','double_path':'regressor_.regressor_.coef_'}.get(mode,'regressor_.coef_')
   if mode=='feature_transform':Pipeline([('target',target),('reg',leaf)]).fit(x,truth[:,0])
   elif mode in ['auto_recursive','recursive_double_path','recursive_bare_path']:
    RFE(leaf if mode=='recursive_bare_path' else target,n_features_to_select=2,importance_getter='auto' if mode=='auto_recursive' else 'regressor_.coef_' if mode=='recursive_bare_path' else 'regressor_.regressor_.coef_').fit(x,truth[:,0])
   else:
    model=SelectFromModel(leaf if mode=='bare_path' else target,prefit=mode=='unfitted',importance_getter=getter)
    model.fit(x,truth[:,0],**({'sample_weight':[1.]} if mode=='weights' else {}))
    if mode=='nan':
     gx=x.copy();gx[0,0]=np.nan;model.transform(gx)
    else:model.get_support()
  except (ValueError,TypeError,AttributeError) as error:guards[mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 maximum=0.;save()
 for kind in range(4):
  for transform in range(2):
   for inside in range(2):
    for outside in range(2):
     for storage in range(3):
      for outputs,rank in [(1,0),(1,1),(2,1)]:
       for weighted in range(2):
        name=f'kind{kind}_transform{transform}_inside{inside}_outside{outside}_storage{storage}_outputs{outputs}_rank{rank}_weighted{weighted}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
        base=Ridge(alpha=.7,solver='lsqr',tol=1e-12).set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
        if inside:base=Pipeline([('scale',StandardScaler(with_mean=False).set_fit_request(sample_weight=False)),('reg',base)])
        target=TransformedTargetRegressor(regressor=base,**(dict(transformer=StandardScaler()) if transform==0 else dict(func=np.log1p,inverse_func=np.expm1)))
        getter='regressor_.'+('named_steps.reg.' if inside else '')+'coef_'
        prototype=target
        if outside:
         prototype=Pipeline([('scale',StandardScaler(with_mean=False).set_fit_request(sample_weight=False)),('target',target)]);getter='named_steps.target.'+getter
        yy=truth[:,:outputs].copy()
        if not rank:yy=yy[:,0]
        design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage];kwargs=dict(sample_weight=w) if weighted else {}
        with warnings.catch_warnings():
         warnings.simplefilter('ignore');prototype.fit(design,yy,**kwargs);before=prototype.predict(x).copy()
         if kind<=1:model=SelectFromModel(prototype,prefit=kind==1,importance_getter=getter,threshold='median',max_features=2,norm_order=-2)
         elif kind==2:model=RFE(prototype,n_features_to_select=2,step=.4,importance_getter=getter)
         else:model=RFECV(prototype,cv=KFold(3),step=.4,importance_getter=getter,scoring=get_scorer('r2').set_score_request(sample_weight=bool(weighted)))
         model.fit(design[:1,:2] if kind==1 else design,yy,**kwargs)
         expected=dict(support=model.get_support().astype(float),features=np.array([model.get_support().sum(),model.n_features_in_]),dense=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),inverse=model.inverse_transform(model.transform(x)).ravel(order='F'),before=before.ravel(order='F'),after=prototype.predict(x).ravel(order='F'))
         if kind<=1:
          expected.update(importance=_get_feature_importances(model.estimator_,getter,transform_func='norm',norm_order=-2),threshold=np.array([model.threshold_]))
         else:
          if kind==2:
           with sklearn.config_context(enable_metadata_routing=False):
            score=model.estimator_.score(model.transform(x),yy,**kwargs) if weighted else model.score(x,yy)
          else:score=model.score(x,yy,**kwargs)
          expected.update(ranking=model.ranking_.astype(float),prediction=model.predict(x).ravel(order='F'),score=np.array([score]))
         if kind==3:expected.update(counts=model.cv_results_['n_features'].astype(float),mean=model.cv_results_['mean_test_score'],std=model.cv_results_['std_test_score'],split=np.column_stack([model.cv_results_[f'split{j}_test_score'] for j in range(3)]).ravel(order='F'))
        np.testing.assert_array_equal(expected['before'],expected['after'])
        (folder/'expected.json').write_text(json.dumps({n:np.asarray(v).tolist() for n,v in expected.items()},indent=2)+'\n')
        values=yy.reshape(36,outputs);data=folder/'input.txt';data.write_text(f'36 5 {kind} {transform} {inside} {outside} {storage} {outputs} {rank} {weighted}\n'+'\n'.join(' '.join(map(str,[*x[i],*values[i],w[i]])) for i in range(36))+'\n')
        output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True,timeout=120);(folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
        actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),(name,actual.keys(),expected.keys())
        np.testing.assert_array_equal(actual['before'],actual['after'])
        errors={}
        for key,val in expected.items():
         val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
         errors[key]=float(np.max(np.abs(actual[key]-val),initial=0));maximum=max(maximum,errors[key])
        report['cases'].append(dict(name=name,maximum_errors=errors));save()
 assert len(report['cases'])==576
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} target-wrapper importance configurations PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
