"""SelectFromModel named Pipeline importance paths vs raw sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,Lasso,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(781);x=rng.normal(size=(36,5));truth=np.column_stack([2*x[:,0]-3*x[:,2]+rng.normal(0,.1,36),x[:,1]-2*x[:,4]+rng.normal(0,.1,36)])
 w=1+np.arange(36)%5*.1
 report=dict(status='running',cases=[],source_inputs={})
 for obj in [PCA,Pipeline,StandardScaler,Ridge,Lasso,LogisticRegression,DecisionTreeClassifier,SelectFromModel,_get_feature_importances]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 for mode in ['auto','unknown','malformed','attribute','width','prefit','weights','nan','sparse_solver']:
  try:
   pipe=Pipeline([('scale',PCA(n_components=2) if mode=='width' else StandardScaler(with_mean=False)),('reg',Ridge(solver='cholesky'))])
   getter={'auto':'auto','unknown':'named_steps.missing.coef_','malformed':'named_steps.reg','attribute':'named_steps.reg.feature_importances_'}.get(mode,'named_steps.reg.coef_')
   guard=SelectFromModel(pipe,prefit=mode=='prefit',importance_getter=getter)
   guard.fit(sparse.csr_matrix(x) if mode=='sparse_solver' else x,truth[:,0],**({'reg__sample_weight':[1.]} if mode=='weights' else {}))
   if mode in ['width','nan']:
    gx=x.copy()
    if mode=='nan':gx[0,0]=np.nan
    guard.transform(gx)
   else:guard.get_support()
  except (ValueError,TypeError,AttributeError,IndexError) as error:guards[mode]=type(error).__name__
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 maximum=0.;save()
 for k in range(1,5):
  for nested in range(2):
   for storage in range(3):
    for prefit in range(2):
     for outputs,rank in ([(1,0),(1,1),(2,1)] if k in [1,2] else [(1,0),(1,1)]):
      for weighted in range(2):
       for config in range(2):
        name=f'k{k}_nested{nested}_storage{storage}_prefit{prefit}_outputs{outputs}_rank{rank}_weighted{weighted}_config{config}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
        base=[None,Ridge(alpha=.7,solver='lsqr',tol=1e-12),DecisionTreeClassifier(max_depth=4,random_state=7),Lasso(alpha=.03,tol=1e-11,max_iter=10000),LogisticRegression(solver='lbfgs',tol=1e-10,max_iter=10000)][k]
        target=(truth[:,:outputs]>0).astype(int) if k in [2,4] else truth[:,:outputs]
        if not rank:target=target[:,0]
        prototype=Pipeline([('scale',StandardScaler(with_mean=False)),('reg',base)])
        if nested:prototype=Pipeline([('scale',StandardScaler(with_mean=False)),('inner',prototype)])
        getter=('named_steps.inner.' if nested else '')+'named_steps.reg.'+('feature_importances_' if k==2 else 'coef_')
        design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage]
        kwargs={('inner__' if nested else '')+'reg__sample_weight':w} if weighted else {}
        with warnings.catch_warnings():
         warnings.simplefilter('ignore');prototype.fit(design,target,**kwargs);before=prototype.predict(x).copy()
         model=SelectFromModel(prototype,prefit=bool(prefit),importance_getter=getter,threshold='median' if config else None,max_features=2 if config else None,norm_order=-2 if config else 1)
         model.fit(design[:1,:2] if prefit else design,target,**kwargs)
         importance=_get_feature_importances(model.estimator_,getter,transform_func='norm',norm_order=model.norm_order)
        expected=dict(before=before.ravel(order='F'),after=prototype.predict(x).ravel(order='F'),importance=importance,threshold=np.array([model.threshold_]),support=model.get_support().astype(float),features=np.array([model.n_features_in_]),dense=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),inverse=model.inverse_transform(model.transform(x)).ravel(order='F'))
        np.testing.assert_array_equal(expected['before'],expected['after'])
        (folder/'expected.json').write_text(json.dumps({n:np.asarray(v).tolist() for n,v in expected.items()},indent=2)+'\n')
        data=folder/'input.txt';yy=target.reshape(36,outputs)
        data.write_text(f'36 5 {k} {nested} {storage} {prefit} {outputs} {rank} {weighted} {config}\n'+'\n'.join(' '.join(map(str,[*x[i],*yy[i],w[i]])) for i in range(36))+'\n')
        output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True,timeout=120);(folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
        actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
        np.testing.assert_array_equal(actual['before'],actual['after'])
        errors={}
        for key,val in expected.items():
         val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
         errors[key]=float(np.max(np.abs(actual[key]-val),initial=0));maximum=max(maximum,errors[key])
        report['cases'].append(dict(name=name,maximum_errors=errors));save()
 assert len(report['cases'])==480
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} Pipeline selector cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
