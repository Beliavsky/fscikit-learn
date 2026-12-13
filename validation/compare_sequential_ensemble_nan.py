"""Compare sequential selector missing-value behavior with sklearn 1.6.1."""
from pathlib import Path
import argparse,json,subprocess,hashlib,inspect
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.feature_selection._base import SelectorMixin
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,BaggingRegressor,BaggingClassifier
from sklearn.linear_model import Ridge
from sklearn.utils import get_tags
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1' and not sklearn.get_config()['enable_metadata_routing']
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);clean=rng.normal(size=(36,4));y=3*clean[:,2]-2*clean[:,3];ym=np.column_stack([y,clean[:,0]+2*clean[:,3]])
 labels=(y>np.median(y)).astype(int);w=1+np.arange(36)%7*.2
 classes=[make_pipeline,StandardScaler,SequentialFeatureSelector,SelectorMixin,DecisionTreeRegressor,DecisionTreeClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier,BaggingRegressor,BaggingClassifier,Ridge,get_tags,clone]
 report={'status':'running','cases':[],'source_inputs':{}}
 for cls in classes:
  f=inspect.getsourcefile(cls);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save();maximum=0.
 for k in range(1,10):
  for missing in ([False] if k in [7,8] else [False,True]):
   x=clean.copy()
   if missing:x[rng.rand(*x.shape)<.12]=np.nan
   storages=[0] if missing or k in [3,4] else [0,1,2]
   for storage in storages:
    for direction in [1,2]:
     for pretrained in [0,1]:
      classifier=k in [2,4,6]
      scoring=(0 if direction==1 else (2+pretrained if classifier else 1))
      name=f'k{k}_missing{int(missing)}_storage{storage}_direction{direction}_pre{pretrained}_scoring{scoring}'
      folder=a.output_dir/name;folder.mkdir(exist_ok=True)
      hist=dict(max_iter=3,min_samples_leaf=3,max_leaf_nodes=7,random_state=7,warm_start=True,early_stopping=False)
      if k==1:base=DecisionTreeRegressor(max_depth=4,random_state=7)
      elif k==2:base=DecisionTreeClassifier(max_depth=4,random_state=7)
      elif k==3:base=HistGradientBoostingRegressor(**hist)
      elif k==4:base=HistGradientBoostingClassifier(**hist)
      elif k==6:base=BaggingClassifier(n_estimators=3,random_state=7,warm_start=True)
      else:
       leaf=Ridge(alpha=.5,solver='lsqr',tol=1e-12) if k==7 else (DecisionTreeRegressor(max_depth=4,random_state=7,criterion='absolute_error') if k==8 else None)
       base=BaggingRegressor(estimator=leaf,n_estimators=3,random_state=7,warm_start=True)
      target=ym if k==9 else (labels if classifier else y)
      if pretrained:base.fit(x,target,sample_weight=w)
      score_name={0:None,1:'neg_mean_squared_error',2:'roc_auc',3:'neg_log_loss'}[scoring]
      model=SequentialFeatureSelector(base,n_features_to_select=2,cv=3,direction='forward' if direction==1 else 'backward',scoring=score_name)
      train=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage];model.fit(train,target)
      expected=dict(support=model.support_.astype(float),shape=np.array([model.n_features_in_,model.n_features_to_select_]),transform=model.transform(x).ravel(order='F'),transform_csr=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),transform_csc=model.transform(sparse.csc_matrix(x)).toarray().ravel(order='F'),inverse_sparse=model.inverse_transform(model.transform(sparse.csr_matrix(x))).toarray().ravel(order='F'),inverse_dense=model.inverse_transform(model.transform(np.nan_to_num(x))).ravel(order='F'))
      if k not in [7,8]:
       q=x.copy();q[0,np.flatnonzero(model.support_)[0]]=np.inf;q[1,np.flatnonzero(model.support_)[-1]]=np.nan
       expected.update(nonfinite_dense=model.transform(q).ravel(order='F'),nonfinite_csr=model.transform(sparse.csr_matrix(q)).toarray().ravel(order='F'))
      (folder/'expected.json').write_text(json.dumps({key:val.tolist() for key,val in expected.items()},indent=2)+'\n')
      data=folder/'input.txt';data.write_text(f'36 4 {k} {storage} {direction} {pretrained} {scoring}\n'+'\n'.join(' '.join(map(str,[*x[i],y[i],ym[i,1],labels[i],w[i]])) for i in range(36))+'\n')
      output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True)
      (folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stderr)
      actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
      errors={}
      for key,val in expected.items():
       np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
       finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
      report['cases'].append(dict(name=name,maximum_errors=errors));save()
 guards={}
 def reject(name,fn):
  try:fn()
  except (ValueError,TypeError) as error:guards[name]=str(error)
  else:raise AssertionError(name+' unexpectedly accepted')
 missing=clean.copy();missing[:,0]=np.nan
 reject('strict_fit',lambda:SequentialFeatureSelector(BaggingRegressor(estimator=Ridge(),n_estimators=3),n_features_to_select=2,cv=3).fit(missing,y))
 reject('sparse_nan',lambda:SequentialFeatureSelector(BaggingRegressor(n_estimators=3),n_features_to_select=2,cv=3).fit(sparse.csr_matrix(missing),y))
 model=SequentialFeatureSelector(DecisionTreeRegressor(max_depth=4,random_state=7),n_features_to_select=2,cv=3).fit(clean,y)
 model.estimator.criterion='absolute_error';reject('dynamic_strict',lambda:model.transform(missing))
 model=SequentialFeatureSelector(DecisionTreeRegressor(criterion='absolute_error',max_depth=4,random_state=7),n_features_to_select=2,cv=3).fit(clean,y)
 model.estimator.criterion='squared_error';model.transform(missing)
 reduced=model.transform(clean);reduced[0,0]=np.nan;reject('inverse_nan',lambda:model.inverse_transform(reduced))
 reject('pipeline_nan',lambda:SequentialFeatureSelector(make_pipeline(StandardScaler(),HistGradientBoostingRegressor(max_iter=3)),n_features_to_select=2,cv=3).fit(missing,y))
 infinite=clean.copy();infinite[:,0]=np.inf
 reject('fit_inf',lambda:SequentialFeatureSelector(BaggingRegressor(n_estimators=3,random_state=7),n_features_to_select=2,cv=3).fit(infinite,y))
 data=a.output_dir/'fit_inf_input.txt'
 data.write_text('36 4 5 0 1 0 0\n'+'\n'.join(' '.join(map(str,[*infinite[i],y[i],ym[i,1],labels[i],w[i]])) for i in range(36))+'\n')
 proc=subprocess.run([str(a.driver),str(data),str(a.output_dir/'fit_inf_native.txt')],capture_output=True,text=True)
 output=proc.stdout+proc.stderr;(a.output_dir/'fit_inf_native.log').write_text(output)
 assert proc.returncode!=0 and 'tree training features contain infinity' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output
 report['native_additional_guards']=dict(fit_inf=dict(returncode=proc.returncode,diagnostic='tree training features contain infinity'))
 report.update(status='passed',source_guards=guards,maximum_absolute_error=maximum,case_count=len(report['cases']));save()
 print(f'{len(report["cases"])} sequential ensemble missing-value cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
