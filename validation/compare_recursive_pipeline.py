"""RFE/RFECV Pipeline bases vs sklearn 1.6.1, including weighted named scorers."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression,TweedieRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import RFE,RFECV
from sklearn.model_selection import KFold
from sklearn.metrics import get_scorer
from sklearn.feature_selection._base import _get_feature_importances

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=True);a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(813);x=rng.normal(size=(36,5));truth=np.column_stack([2*x[:,0]-3*x[:,2]+rng.normal(0,.1,36),x[:,1]-2*x[:,4]+rng.normal(0,.1,36)]);positive=np.exp(.3*x[:,0]-.2*x[:,2])+.05*(1+np.sin(np.arange(36)))
 w=1+np.arange(36)%5*.1
 report=dict(status='running',metadata_routing=True,cases=[],source_inputs={})
 for obj in [Pipeline,StandardScaler,Ridge,LogisticRegression,TweedieRegressor,DecisionTreeClassifier,RFE,RFECV,KFold,_get_feature_importances,get_scorer]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 for mode in ['auto','unknown','attribute','center','weights','nan','no_decision','unknown_score','invalid_step']:
  try:
   base=DecisionTreeClassifier(max_depth=3).set_fit_request(sample_weight=True).set_score_request(sample_weight=True) if mode=='no_decision' else Ridge(solver='lsqr',tol=1e-12).set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
   pipe=Pipeline([('scale',StandardScaler(with_mean=mode=='center').set_fit_request(sample_weight=False)),('reg',base)])
   getter={'auto':'auto','unknown':'named_steps.missing.coef_','attribute':'named_steps.reg.feature_importances_'}.get(mode,'named_steps.reg.feature_importances_' if mode=='no_decision' else 'named_steps.reg.coef_')
   guard=RFECV(pipe,cv=KFold(3),scoring='missing_score',importance_getter=getter) if mode=='unknown_score' else RFE(pipe,n_features_to_select=2,step=0 if mode=='invalid_step' else 1,importance_getter=getter)
   gy=(truth[:,0]>0).astype(int) if mode=='no_decision' else truth[:,0]
   guard.fit(sparse.csr_matrix(x) if mode=='center' else x,gy,sample_weight=[1.] if mode=='weights' else w)
   if mode=='no_decision':guard.decision_function(x)
   elif mode=='nan':
    gx=x.copy();gx[0,0]=np.nan;guard.transform(gx)
   else:raise AssertionError(mode+' Source unexpectedly accepted')
  except (ValueError,TypeError,AttributeError) as error:
   guards[mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 maximum=0.;save()
 def case(k,nested,storage,cv,outputs,rank,wm,config,scorer):
  nonlocal maximum
  name=f'k{k}_nested{nested}_storage{storage}_cv{cv}_outputs{outputs}_rank{rank}_wm{wm}_config{config}_scorer{scorer}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
  base=[None,Ridge(alpha=.7,solver='lsqr',tol=1e-12),DecisionTreeClassifier(max_depth=4,random_state=7),LogisticRegression(solver='lbfgs',tol=1e-10,max_iter=10000),TweedieRegressor(power=1.5,alpha=.1,tol=1e-10,max_iter=10000)][k]
  base.set_fit_request(sample_weight=True);base.set_score_request(sample_weight=True)
  target=(truth[:,:outputs]>0).astype(int) if k in [2,3] else positive[:,None] if k==4 else truth[:,:outputs]
  if not rank:target=target[:,0]
  prototype=Pipeline([('scale',StandardScaler(with_mean=False).set_fit_request(sample_weight=False)),('reg',base)])
  if nested:prototype=Pipeline([('scale',StandardScaler(with_mean=False).set_fit_request(sample_weight=False)),('inner',prototype)])
  getter=('named_steps.inner.' if nested else '')+'named_steps.reg.'+('feature_importances_' if k==2 else 'coef_')
  design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage];kwargs=dict(sample_weight=w) if wm else {}
  score_name=None if scorer==0 else ('neg_log_loss' if k in [2,3] else 'neg_mean_squared_error') if scorer==1 else ('roc_auc' if k in [2,3] else 'r2') if scorer==2 else 'accuracy'
  if scorer==5:score_name='accuracy' if k in [2,3] else 'r2'
  score=get_scorer(score_name).set_score_request(sample_weight=wm==2) if score_name else None
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');prototype.fit(design,target,**kwargs);before=prototype.predict(x).copy()
   model=RFECV(prototype,cv=KFold(3),scoring=score,step=.4 if config else 1,importance_getter=getter) if cv else RFE(prototype,n_features_to_select=2,step=.4 if config else 1,importance_getter=getter)
   model.fit(design,target,**kwargs)
   score_kwargs=dict(sample_weight=w) if wm==2 and (not cv or scorer!=0) else {}
   expected=dict(support=model.support_.astype(float),ranking=model.ranking_.astype(float),features=np.array([model.n_features_,model.n_features_in_]),prediction=model.predict(x).ravel(order='F'),score=np.array([model.score(x,target,**score_kwargs)]),dense=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),inverse=model.inverse_transform(model.transform(x)).ravel(order='F'),before=before.ravel(order='F'),after=prototype.predict(x).ravel(order='F'))
   if outputs==1 and k in [2,3]:
    expected['proba']=model.predict_proba(x).ravel(order='F')
    if k==3:expected['decision']=model.decision_function(x).ravel(order='F')
  np.testing.assert_array_equal(expected['before'],expected['after'])
  if cv:
   expected.update(counts=model.cv_results_['n_features'].astype(float),mean=model.cv_results_['mean_test_score'],std=model.cv_results_['std_test_score'],split=np.column_stack([model.cv_results_[f'split{j}_test_score'] for j in range(3)]).ravel(order='F'))
  (folder/'expected.json').write_text(json.dumps({n:np.asarray(v).tolist() for n,v in expected.items()},indent=2)+'\n')
  yy=target.reshape(36,outputs);data=folder/'input.txt';data.write_text(f'36 5 {k} {nested} {storage} {cv} {outputs} {rank} {wm} {config} {scorer}\n'+'\n'.join(' '.join(map(str,[*x[i],*yy[i],w[i]])) for i in range(36))+'\n')
  output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True,timeout=120);(folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
  actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
  np.testing.assert_array_equal(actual['before'],actual['after'])
  errors={}
  for key,val in expected.items():
   val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
   errors[key]=float(np.max(np.abs(actual[key]-val),initial=0));maximum=max(maximum,errors[key])
  report['cases'].append(dict(name=name,maximum_errors=errors));save()
 for k in range(1,5):
  for nested in range(2):
   for storage in range(3):
    for cv in range(2):
     for outputs,rank in ([(1,0),(1,1),(2,1)] if k in [1,2] else [(1,0),(1,1)] if k==3 else [(1,0)]):
      for config,wm in [(0,0),(1,1),(0,2)]:
       scorer=(3 if k==2 and outputs==2 else 1) if cv and wm==2 else 0
       case(k,nested,storage,cv,outputs,rank,wm,config,scorer)
    case(k,nested,storage,1,1,0,2,1,2)
    case(k,nested,storage,1,1,0,2,1,5)
 assert len(report['cases'])==372
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} recursive Pipeline configurations PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
