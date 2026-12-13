"""Raw sklearn 1.6.1 SelectFromModel SVM comparisons, including sparse-coefficient failures."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
import sklearn.svm._base as svm_base
import numpy.linalg._linalg as numpy_linalg
import scipy.sparse._base as sparse_base
import scipy.sparse._compressed as sparse_compressed
from sklearn.svm import LinearSVC,LinearSVR,SVC,NuSVC,SVR,NuSVR
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._base import _get_feature_importances

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(742);x=rng.normal(size=(36,5));y=2*x[:,0]-3*x[:,2]+.2*x[:,4];labels=np.arange(36)%3
 w=1+np.arange(36)%5*.1
 report=dict(status='running',cases=[],source_inputs={})
 for obj in [LinearSVC,LinearSVR,SVC,NuSVC,SVR,NuSVR,SelectFromModel,_get_feature_importances]:
  path=inspect.getsourcefile(obj)
  if path:report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 for module in [svm_base,numpy_linalg,sparse_base,sparse_compressed]:
  path=module.__file__;report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 guards={}
 for mode in ['rbf','multioutput','nan','feature_getter','prefit']:
  try:
   guard=SelectFromModel(SVC() if mode=='rbf' else LinearSVC(dual=False),prefit=mode=='prefit',importance_getter='feature_importances_' if mode=='feature_getter' else 'auto')
   gx=x.copy()
   if mode=='nan':gx[0,0]=np.nan
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');guard.fit(gx,np.column_stack([labels,labels]) if mode=='multioutput' else labels)
   guard.get_support()
  except (ValueError,TypeError,AttributeError) as error:guards[mode]=type(error).__name__
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 report['source_guards']=guards
 maximum=0.;rejections=0;save()
 for k in range(1,10):
  for storage in range(3):
   for prefit in range(2):
    for rank in range(2):
     for config in range(3):
      name=f'k{k}_storage{storage}_prefit{prefit}_rank{rank}_config{config}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
      if k in [1,7]:base=LinearSVC(penalty='l1' if k==7 else 'l2',dual=False,tol=1e-10,max_iter=10000,random_state=7)
      elif k==2:base=LinearSVR(loss='squared_epsilon_insensitive',dual=False,epsilon=.1,tol=1e-10,max_iter=10000,random_state=7)
      elif k==9:base=NuSVR(kernel='linear',tol=1e-9,nu=.3,max_iter=1000)
      elif k==6:base=NuSVR(kernel='linear',nu=.3)
      elif k==8:base=NuSVC(kernel='linear',tol=1e-9,nu=.3,max_iter=1000)
      else:base=[SVC,NuSVC,SVR,NuSVR][k-3](kernel='linear',tol=1e-9,**({'nu':.3} if k in [4,6] else {}))
      target=(np.argmax(x[:,:3],axis=1) if k==4 else labels) if k in [1,3,4,7,8] else y
      design=[x,sparse.csr_matrix(x),sparse.csc_matrix(x)][storage];kwargs={} if config==0 else dict(sample_weight=w)
      with warnings.catch_warnings():
       warnings.simplefilter('ignore');base.fit(design,target,**kwargs)
      getter='coef_' if config==1 else 'auto'
      if config==2 and k in [3,4,5,6,8,9]:getter=lambda est:est.coef_.toarray() if sparse.issparse(est.coef_) else est.coef_
      model=SelectFromModel(base,prefit=bool(prefit),importance_getter=getter,threshold=[None,'median',-np.inf][config],norm_order=[1,-2,np.inf][config],max_features=2 if config==2 else None)
      failure=None
      try:
       with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(design[:1,:2] if prefit else design,target[:,None] if rank else target,**kwargs)
       importance=_get_feature_importances(model.estimator_,getter,transform_func='norm',norm_order=model.norm_order)
       expected=dict(importance=importance,threshold=np.array([model.threshold_]),support=model.get_support().astype(float),features=np.array([model.n_features_in_]),dense=model.transform(x).ravel(order='F'),sparse=model.transform(sparse.csr_matrix(x)).toarray().ravel(order='F'),inverse=model.inverse_transform(model.transform(x)).ravel(order='F'))
       if k in [4,6,8,9]:expected.update(fit_status=np.array([model.estimator_.fit_status_]),iterations=np.atleast_1d(model.estimator_.n_iter_).astype(float))
       (folder/'expected.json').write_text(json.dumps({n:np.asarray(v).tolist() for n,v in expected.items()},indent=2)+'\n')
      except (ValueError,TypeError,AttributeError) as error:
       failure=dict(type=type(error).__name__,message=str(error));(folder/'source_error.json').write_text(json.dumps(failure,indent=2)+'\n')
      expected_failure=k in [3,4,5,6,8,9] and storage!=0 and config!=2
      assert bool(failure)==expected_failure,(name,failure,'unexpected Source acceptance/rejection')
      if failure:assert (failure['type'] in ['AxisError','ValueError'] and ('axis' in failure['message'] or 'WRITEBACKIFCOPY' in failure['message'])) or (failure['type']=='TypeError' and failure['message']=='sparse matrix is not square'),failure
      data=folder/'input.txt';data.write_text(f'36 5 {k} {storage} {prefit} {rank} {config}\n'+'\n'.join(' '.join(map(str,[*x[i],target[i],w[i]])) for i in range(36))+'\n')
      output=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True,timeout=120);(folder/'native.log').write_text(proc.stdout+proc.stderr)
      if failure:
       assert proc.returncode!=0 and 'SelectFromModel sklearn 1.6.1 sparse kernel coefficients require an array callback' in proc.stdout and 'SIGFPE' not in proc.stderr and 'Fortran runtime error' not in proc.stderr,(name,failure,proc.stdout,proc.stderr)
       rejections+=1;report['cases'].append(dict(name=name,source_rejection=failure));save();continue
      assert proc.returncode==0,(name,proc.stdout,proc.stderr)
      actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())};assert actual.keys()==expected.keys(),name
      errors={}
      for key,val in expected.items():
       val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
       finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
      report['cases'].append(dict(name=name,maximum_errors=errors));save()
 assert len(report['cases'])==324 and rejections==96
 report.update(status='passed',case_count=len(report['cases']),source_rejections=rejections,maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} SVM selector configurations PASS ({rejections} matching Source rejections); max error {maximum:.3g}')
if __name__=='__main__':main()
