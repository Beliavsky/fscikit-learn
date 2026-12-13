"""SelectFromModel quantile delegation and prefit coefficient metadata vs sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
import scipy
import scipy.optimize._linprog as linprog_source
import scipy.optimize._linprog_highs as highs_source
from sklearn.linear_model import QuantileRegressor,LogisticRegression,RidgeClassifier,MultiTaskElasticNet,MultiTaskLasso
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(713);x=rng.normal(size=(36,5));truth=np.column_stack([2*x[:,0]-3*x[:,2]+rng.exponential(.3,36),x[:,1]-2*x[:,4]+rng.normal(0,.05,36)]);labels=np.argmax(x[:,:3],axis=1)
 w=1+np.arange(36)%5*.1;w[0]=0
 report=dict(status='running',numpy_version=np.__version__,scipy_version=scipy.__version__,cases=[],source_inputs={})
 for obj in [QuantileRegressor,LogisticRegression,RidgeClassifier,MultiTaskElasticNet,MultiTaskLasso,LinearDiscriminantAnalysis,SelectFromModel,_get_feature_importances]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 for module in [linprog_source,highs_source]:
  path=module.__file__;report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 for mode in ['multioutput','nan','weight_count','level','prefit']:
  try:
   guard=SelectFromModel(QuantileRegressor(alpha=.02,quantile=0 if mode=='level' else .5),prefit=mode=='prefit')
   gx=x.copy()
   if mode=='nan':gx[0,0]=np.nan
   guard.fit(gx,truth if mode=='multioutput' else truth[:,0],**({'sample_weight':[1.]} if mode=='weight_count' else {}))
   guard.get_support()
  except (ValueError,TypeError,AttributeError) as error:guards[mode]=type(error).__name__
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 maximum=0.;save()
 for k in range(1,7):
  for level,alpha in ([(q,alpha) for q in [.2,.5,.8] for alpha in [.02,.12]] if k==1 else [(.5,.02)]):
   for storage in range(3):
    for prefit in ([0,1] if k==1 else [1]):
     for rank in ([0,1] if k==1 else [0]):
      for weighted in ([0,1] if k==1 else [0]):
       for config in range(2):
        name=f'k{k}_q{level}_alpha{alpha}_storage{storage}_prefit{prefit}_rank{rank}_weighted{weighted}_config{config}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
        base=[None,QuantileRegressor(quantile=level,alpha=alpha),LogisticRegression(solver='lbfgs',tol=1e-10,max_iter=10000),RidgeClassifier(alpha=.7,solver='cholesky'),LinearDiscriminantAnalysis(solver='lsqr',shrinkage=.2),MultiTaskElasticNet(alpha=.03,l1_ratio=.7,tol=1e-11,max_iter=10000),MultiTaskLasso(alpha=.03,tol=1e-11,max_iter=10000)][k]
        target=labels if k in [2,3,4] else truth if k in [5,6] else truth[:,0]
        design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage];kwargs=dict(sample_weight=w) if weighted else {}
        with warnings.catch_warnings():
         warnings.simplefilter('ignore');base.fit(design if k==1 else x,target,**kwargs)
         model=SelectFromModel(base,prefit=bool(prefit),threshold='median' if config else None,max_features=2 if config else None,importance_getter='coef_' if config else 'auto',norm_order=-2 if config else 1)
         model.fit(design[:1,:2] if prefit else design,target[:,None] if rank else target,**kwargs)
         importance=_get_feature_importances(model.estimator_,model.importance_getter,transform_func='norm',norm_order=model.norm_order)
        expected=dict(importance=importance,threshold=np.array([model.threshold_]),support=model.get_support().astype(float),features=np.array([model.n_features_in_]),dense=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),inverse=model.inverse_transform(model.transform(x)).ravel(order='F'))
        (folder/'expected.json').write_text(json.dumps({n:np.asarray(v).tolist() for n,v in expected.items()},indent=2)+'\n')
        data=folder/'input.txt';yy=truth.copy()
        if k in [2,3,4]:yy[:,0]=labels
        data.write_text(f'36 5 {k} {storage} {prefit} {rank} {weighted} {config} {level} {alpha}\n'+'\n'.join(' '.join(map(str,[*x[i],*yy[i],w[i]])) for i in range(36))+'\n')
        output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True,timeout=120);(folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stdout,proc.stderr)
        actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
        errors={}
        for key,val in expected.items():
         val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
         errors[key]=float(np.max(np.abs(actual[key]-val),initial=0));maximum=max(maximum,errors[key])
        report['cases'].append(dict(name=name,maximum_errors=errors));save()
 assert len(report['cases'])==318
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} quantile/prefit selector cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
