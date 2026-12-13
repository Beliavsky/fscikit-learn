"""Compare recursive selectors with unmodified sklearn 1.6.1."""
from pathlib import Path
import argparse,json,subprocess,hashlib,inspect
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.feature_selection._base import SelectorMixin
from sklearn.utils.validation import validate_data
from sklearn.utils import get_tags
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier,ExtraTreeRegressor,ExtraTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,BaggingRegressor,BaggingClassifier
from sklearn.metrics import get_scorer

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1'
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);clean=rng.normal(size=(48,5));y=3*clean[:,1]-2*clean[:,3];ym=np.column_stack([y,clean[:,0]+2*clean[:,3]])
 labels=(y>np.median(y)).astype(int);w=1+np.arange(48)%7*.2
 classes=[HistGradientBoostingRegressor,HistGradientBoostingClassifier,BaggingRegressor,BaggingClassifier,DecisionTreeRegressor,Ridge]
 report={'status':'running','cases':[],'source_inputs':{}}
 for cls in [RFE,RFECV,SelectorMixin,validate_data,get_tags,clone,get_scorer,*classes]:
  f=inspect.getsourcefile(cls);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 maximum=0.
 for k in range(1,9):
  for missing in ([False] if k in [6,7] else [False,True]):
   x=clean.copy()
   if missing:x[rng.rand(*x.shape)<.12]=np.nan
   storages=[0] if missing or k in [1,2,8] else [0,1,2]
   for storage in storages:
    for pretrained in [0,1]:
     for kind in ([1,2,3,4] if k in [2,4,8] else [1,2]):
      name=f'k{k}_missing{int(missing)}_storage{storage}_pre{pretrained}_kind{kind}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
      hist=dict(max_iter=3,min_samples_leaf=3,max_leaf_nodes=7,random_state=7,warm_start=True,early_stopping=False)
      if k==1:base=HistGradientBoostingRegressor(**hist)
      elif k==2:base=HistGradientBoostingClassifier(**hist)
      elif k in [3,5,6,7]:
       leaf=DecisionTreeRegressor(max_depth=4,random_state=7,criterion='absolute_error') if k==6 else (Ridge(alpha=.5,solver='lsqr',tol=1e-12) if k==7 else None)
       base=BaggingRegressor(estimator=leaf,n_estimators=3,random_state=7,warm_start=True)
      else:base=BaggingClassifier(estimator=HistGradientBoostingClassifier(**hist) if k==8 else None,n_estimators=3,random_state=7,warm_start=True)
      if k==8 and pretrained:base.estimator.fit(x,labels,sample_weight=w)
      target=ym if k==5 else (labels if k in [2,4,8] else y)
      if pretrained:base.fit(x,target,sample_weight=w)
      importance=lambda est:np.arange(1,est.n_features_in_+1,dtype=float).reshape(1,-1)
      scoring={2:'neg_mean_squared_error',3:'roc_auc',4:'neg_log_loss'}.get(kind,'neg_mean_squared_error')
      model=RFE(base,n_features_to_select=2,importance_getter=importance) if kind==1 else RFECV(base,cv=3,scoring=scoring,importance_getter=importance)
      train=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage]
      # RFE exercises weighted fit; RFECV avoids unrelated default-tree routing
      # limitations and exercises weighted public scorer requests after fitting.
      # Fit uses Source default routing=False: enabling it also changes Bagging
      # bootstrap handling for default estimators without weight requests.
      with sklearn.config_context(enable_metadata_routing=False):
       model.fit(train,target,**({'sample_weight':w} if kind==1 else {}))
      with sklearn.config_context(enable_metadata_routing=kind!=1):
       if kind!=1:model.scoring=get_scorer(scoring).set_score_request(sample_weight=True)
       score=model.score(x,target,sample_weight=w)
      expected=dict(predict=model.predict(x).ravel(order='F'),score=np.array([score]),support=model.support_.astype(float),ranking=model.ranking_,transform=model.transform(x).ravel(order='F'))
      if k in [2,4,8]:
       expected['proba']=model.predict_proba(x).ravel(order='F')
       if k in [2,8]:expected['decision']=model.decision_function(x).ravel(order='F')
       if k in [4,8]:expected['log_proba']=model.predict_log_proba(x).ravel(order='F')
      if kind!=1:expected.update(cv_mean=model.cv_results_['mean_test_score'],cv_std=model.cv_results_['std_test_score'],cv_counts=model.cv_results_['n_features'])
      if k not in [6,7]:
       q=x.copy();q[0,0]=np.inf;q[1,1]=np.nan
       expected.update(nonfinite_dense=model.transform(q).ravel(order='F'),nonfinite_csr=model.transform(sparse.csr_matrix(q)).toarray().ravel(order='F'),nonfinite_csc=model.transform(sparse.csc_matrix(q)).toarray().ravel(order='F'),inverse_csr=model.inverse_transform(model.transform(sparse.csr_matrix(q))).toarray().ravel(order='F'))
      (folder/'expected.json').write_text(json.dumps({key:val.tolist() for key,val in expected.items()},indent=2)+'\n')
      data=folder/'input.txt';data.write_text(f'48 5 {k} {kind} {storage} {pretrained}\n'+'\n'.join(' '.join(map(str,[*x[i],y[i],ym[i,1],labels[i],w[i]])) for i in range(48))+'\n')
      output=folder/'native.txt'
      proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True)
      (folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stderr)
      actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())}
      assert actual.keys()==expected.keys(),name
      errors={}
      for key,val in expected.items():
       np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
       finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
      report['cases'].append(dict(name=name,maximum_errors=errors))
      (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 def reject(name,fn):
  try:fn()
  except (ValueError,TypeError) as error:guards[name]=str(error)
  else:raise AssertionError(name+' unexpectedly accepted')
 missing=clean.copy();missing[0,0]=np.nan
 infinite=clean.copy();infinite[:,0]=np.inf
 importance=lambda est:np.arange(1,est.n_features_in_+1,dtype=float)
 reject('hgb_sparse',lambda:RFE(HistGradientBoostingRegressor(max_iter=3),importance_getter=importance).fit(sparse.csr_matrix(clean),y))
 reject('bag_sparse_nan',lambda:RFE(BaggingRegressor(n_estimators=3,random_state=7),importance_getter=importance).fit(sparse.csr_matrix(missing),y))
 reject('bag_inf',lambda:RFE(BaggingRegressor(n_estimators=3,random_state=7),importance_getter=importance).fit(infinite,y))
 model=RFE(BaggingRegressor(estimator=DecisionTreeRegressor(criterion='absolute_error'),n_estimators=3,random_state=7),importance_getter=importance).fit(clean,y)
 reject('strict_tag',lambda:model.transform(missing))
 model=RFE(BaggingRegressor(n_estimators=3,random_state=7),importance_getter=importance).fit(clean,y)
 model.estimator.estimator=DecisionTreeRegressor(criterion='absolute_error')
 reject('dynamic_bag_tag',lambda:model.transform(missing))
 reject('hgb_auto',lambda:RFE(HistGradientBoostingRegressor(max_iter=3)).fit(clean,y))
 reject('bag_auto',lambda:RFE(BaggingRegressor(n_estimators=3,random_state=7)).fit(clean,y))
 report['source_guards']=guards
 report.update(status='passed',maximum_absolute_error=maximum,case_count=len(report['cases']))
 (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(f'{len(report["cases"])} recursive ensemble missing-value cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
