"""SelectFromModel estimator delegation and missing-value tags vs sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import SelectorMixin,_get_feature_importances
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,RandomForestRegressor,RandomForestClassifier,BaggingRegressor,BaggingClassifier
from sklearn.linear_model import Ridge
from sklearn.utils import get_tags

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1'
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);clean=rng.normal(size=(36,4));regression=np.column_stack([3*clean[:,2]-2*clean[:,3],clean[:,0]+2*clean[:,3]])
 w=1+np.arange(36)%7*.2
 classes=[DecisionTreeRegressor,DecisionTreeClassifier,HistGradientBoostingRegressor,HistGradientBoostingClassifier,RandomForestRegressor,RandomForestClassifier,BaggingRegressor,BaggingClassifier,Ridge]
 report=dict(status='running',cases=[],source_inputs={})
 for obj in [*classes,SelectFromModel,SelectorMixin,_get_feature_importances,get_tags]:
  f=inspect.getsourcefile(obj);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 gx=clean.copy();gx[0,0]=np.nan;gy=regression[:,0]
 for mode in ['ridge_nan','tree_inf','sparse_nan','weights','inverse','criterion']:
  try:
   tree=DecisionTreeRegressor(max_depth=4,random_state=7)
   selector=SelectFromModel(tree)
   if mode=='ridge_nan':SelectFromModel(Ridge()).fit(gx,gy)
   elif mode=='tree_inf':
    inf=gx.copy();inf[1,0]=np.inf;selector.fit(inf,gy)
   elif mode=='sparse_nan':selector.fit(sparse.csr_matrix(gx),gy)
   elif mode=='weights':selector.fit(gx,gy,sample_weight=[1.])
   else:
    selector.fit(gx,gy)
    if mode=='inverse':selector.inverse_transform(np.full((36,selector.get_support().sum()),np.nan))
    else:selector.estimator.set_params(criterion='absolute_error');selector.transform(gx)
  except (ValueError,TypeError) as error:guards[mode]=type(error).__name__
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 save();maximum=0.
 for k,cls in enumerate(classes,1):
  for missing in ([False] if k==9 else [False,True]):
   x=clean.copy()
   if missing:x[rng.rand(*x.shape)<.12]=np.nan
   for outputs in ([1] if k in [3,4,8] else [1,2]):
    for prefit in [0,1]:
     storages=[0,1,2] if prefit or (not missing and k not in [3,4]) else [0]
     for storage in storages:
      for cap in [0,1]:
       name=f'k{k}_missing{int(missing)}_outputs{outputs}_prefit{prefit}_storage{storage}_cap{cap}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
       if k==9:base=cls(alpha=.5,solver='lsqr',tol=1e-12)
       elif k in [3,4]:base=cls(max_iter=3,min_samples_leaf=3,max_leaf_nodes=7,random_state=7,warm_start=True,early_stopping=False)
       elif k in [7,8]:base=cls(n_estimators=3,random_state=7,warm_start=True)
       else:base=cls(max_depth=4,random_state=7,**({'n_estimators':3,'warm_start':True} if k in [5,6] else {}))
       target=regression[:,:outputs].copy()
       if k%2==0:target=(target>0).astype(int)
       if k in [3,4,8]:target=target[:,0]
       with warnings.catch_warnings():
        warnings.simplefilter('ignore');base.fit(x,target,sample_weight=w)
       getter=(lambda est:np.arange(1,est.n_features_in_+1,dtype=float)) if k in [3,4,7,8] else 'auto'
       model=SelectFromModel(base,prefit=bool(prefit),threshold='median',importance_getter=getter,max_features=2 if cap else None)
       design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage]
       if prefit:design=[x[:1,:2],sparse.csr_matrix(x[:1,:2]),sparse.csc_matrix(x[:1,:2])][storage]
       with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(design,target,sample_weight=w)
       importance=_get_feature_importances(model.estimator_,getter,transform_func='norm',norm_order=1)
       expected=dict(support=model.get_support().astype(float),importance=importance,threshold=np.array([model.threshold_]),features=np.array([model.n_features_in_]),transform=model.transform(x).ravel(order='F'),csr=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),csc=model.transform(sparse.csc_matrix(x)).toarray().ravel(order='F'),inverse_sparse=model.inverse_transform(model.transform(sparse.csr_matrix(x))).toarray().ravel(order='F'),inverse_dense=model.inverse_transform(model.transform(np.nan_to_num(x))).ravel(order='F'))
       if k!=9:
        ids=np.flatnonzero(model.get_support());query=x.copy();query[0,ids[0]]=np.inf;query[1,ids[-1]]=np.nan
        expected['nonfinite']=model.transform(query).ravel(order='F')
       (folder/'expected.json').write_text(json.dumps({key:np.asarray(val).tolist() for key,val in expected.items()},indent=2)+'\n')
       target=target.reshape(36,outputs);data=folder/'input.txt';data.write_text(f'36 4 {k} {outputs} {storage} {prefit} {cap}\n'+'\n'.join(' '.join(map(str,[*x[i],*target[i],w[i]])) for i in range(36))+'\n')
       output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True)
       (folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
       actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
       errors={}
       for key,val in expected.items():
        val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
        finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
       report['cases'].append(dict(name=name,maximum_errors=errors));save()
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} model-selector missing-value/delegation cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
