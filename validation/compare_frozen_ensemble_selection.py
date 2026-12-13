"""Frozen ensemble delegates and sequential selection vs sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.frozen import FrozenEstimator
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,RandomForestRegressor,RandomForestClassifier,BaggingRegressor,BaggingClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import cross_val_score
from sklearn.feature_selection._base import SelectorMixin
from sklearn.base import clone

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1'
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);clean=rng.normal(size=(36,4));y=3*clean[:,2]-2*clean[:,3];labels=(y>np.median(y)).astype(int);w=1+np.arange(36)%7*.2
 classes=[DecisionTreeRegressor,DecisionTreeClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier,RandomForestRegressor,RandomForestClassifier,BaggingRegressor,BaggingClassifier,ExtraTreesRegressor,ExtraTreesClassifier]
 report=dict(status='running',cases=[],source_inputs={})
 for obj in [*classes,FrozenEstimator,SequentialFeatureSelector,get_tags,clone,check_is_fitted,cross_val_score,SelectorMixin]:
  f=inspect.getsourcefile(obj);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save();maximum=0.
 for k,cls in enumerate(classes,1):
  for missing in [False,True]:
   x=clean.copy()
   if missing:x[rng.rand(*x.shape)<.12]=np.nan
   for width in [1,2,3]:
    for nested in ([0,1] if width==1 else [1]):
     for direction in [1,2]:
      classifier=k%2==0;count=min(width,2)
      scoring=(2 if classifier and nested else 0) if direction==1 else (3 if classifier else 1)
      storage=0 if missing or k in [3,4] or width==1 else width-1
      name=f'k{k}_missing{int(missing)}_width{width}_nested{nested}_direction{direction}_storage{storage}'
      folder=a.output_dir/name;folder.mkdir(exist_ok=True)
      if k in [3,4]:base=cls(max_iter=3,min_samples_leaf=3,max_leaf_nodes=7,random_state=7,early_stopping=False)
      elif k in [7,8]:base=cls(n_estimators=3,random_state=7)
      else:base=cls(max_depth=4,random_state=7,**({'n_estimators':3} if k>=5 else {}))
      target=labels if classifier else y;train=x[:,-width:];base.fit(train,target,sample_weight=w)
      frozen=FrozenEstimator(FrozenEstimator(base)) if nested else FrozenEstimator(base)
      before=frozen.predict(train)
      expected=dict(features=np.array([width,1 if classifier else 2]),before=before,after=before,methods=np.array([hasattr(frozen,method) for method in ['predict_proba','predict_log_proba','decision_function']],float))
      if classifier:expected.update(proba=frozen.predict_proba(train).ravel(order='F'),classes=frozen.classes_)
      if hasattr(frozen,'predict_log_proba'):expected['log_proba']=frozen.predict_log_proba(train).ravel(order='F')
      if hasattr(frozen,'decision_function'):expected['decision']=frozen.decision_function(train).ravel(order='F')
      model=SequentialFeatureSelector(frozen,n_features_to_select=count,cv=3,direction='forward' if direction==1 else 'backward',scoring={0:None,1:'neg_mean_squared_error',2:'roc_auc',3:'neg_log_loss'}[scoring])
      design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage]
      with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter('always');model.fit(design,target)
      assert np.array_equal(before,frozen.predict(train))
      expected.update(support=model.support_.astype(float),transform=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'))
      (folder/'expected.json').write_text(json.dumps({key:np.asarray(val).tolist() for key,val in expected.items()},indent=2)+'\n')
      data=folder/'input.txt';data.write_text(f'36 4 {k} {width} {direction} {scoring} {storage} {nested} {count}\n'+'\n'.join(' '.join(map(str,[*x[i],y[i],labels[i],w[i]])) for i in range(36))+'\n')
      output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True)
      (folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stderr)
      actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
      errors={}
      for key,val in expected.items():
       val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
       finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
      report['cases'].append(dict(name=name,maximum_errors=errors,source_scoring_failures=sum('Scoring failed' in str(w.message) for w in caught),source_warning_examples=list(dict.fromkeys(str(w.message) for w in caught))));save()
 guard=FrozenEstimator(HistGradientBoostingRegressor(max_iter=3,min_samples_leaf=3).fit(clean[:,:1],y))
 assert not hasattr(guard,'predict_log_proba')
 try:guard.predict(clean)
 except ValueError as error:report['source_guards']=dict(direct_width=str(error))
 else:raise AssertionError('Source direct frozen width mismatch was accepted')
 leaf=DecisionTreeRegressor(max_depth=4,random_state=7).fit(clean[:,:1],y)
 model=SequentialFeatureSelector(FrozenEstimator(leaf),n_features_to_select=1,cv=3).fit(clean,y)
 leaf.criterion='absolute_error';missing=clean.copy();missing[0,0]=np.nan
 try:model.transform(missing)
 except ValueError as error:report['source_guards']['dynamic_tag']=str(error)
 else:raise AssertionError('Source mutated frozen tag was ignored')
 report.update(status='passed',maximum_absolute_error=maximum,case_count=len(report['cases']));save()
 print(f'{len(report["cases"])} frozen ensemble/selector cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
