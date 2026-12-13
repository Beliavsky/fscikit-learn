"""Composed chained-imputation bases versus raw sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,BayesianRidge,ARDRegression,LogisticRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.compose import TransformedTargetRegressor
from sklearn.frozen import FrozenEstimator

def estimator(kind,seed,oldx,oldy):
 ridge=lambda:Ridge(alpha=.3,solver='lsqr',tol=1e-12)
 bayes=lambda:BayesianRidge(tol=1e-6)
 tail={0:ridge,1:bayes,2:lambda:ARDRegression(tol=1e-6),3:lambda:GaussianProcessRegressor(kernel=RBF(1.),optimizer=None,alpha=1e-3),4:bayes,9:bayes,10:bayes}
 if kind==5:return TransformedTargetRegressor(regressor=ridge(),transformer=StandardScaler())
 if kind in [6,7,8]:
  frozen=FrozenEstimator((ridge() if kind==6 else bayes()).fit(oldx,oldy))
  return Pipeline([('scale',StandardScaler()),('reg',frozen)]) if kind==8 else frozen
 if kind==11:return Pipeline([('scale',StandardScaler()),('reg',TransformedTargetRegressor(regressor=ridge(),transformer=StandardScaler()))])
 base=Pipeline([('scale',StandardScaler()),('reg',tail[kind]())])
 if kind==4:base=Pipeline([('scale',StandardScaler()),('reg',base)])
 if kind==9:base=Pipeline([('scale',IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=True,random_state=seed)),('reg',bayes())])
 if kind==10:base=FrozenEstimator(base.fit(oldx,oldy))
 return base

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1';sklearn.set_config(enable_metadata_routing=False);a.output_dir.mkdir(exist_ok=True,parents=True)
 raw=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,19)]);oldy=raw[:10,1].copy();x=raw.copy();x[2::3,0]=-99;x[3::4,2]=-99;q=x[:6].copy();q[q!=-99]+=.13
 report=dict(status='running',cases=[],source_inputs={},source_guards={})
 for obj in [IterativeImputer,Pipeline,StandardScaler,Ridge,BayesianRidge,ARDRegression,GaussianProcessRegressor,TransformedTargetRegressor,FrozenEstimator]:
  path=inspect.getsourcefile(obj);report['source_inputs'][path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for mode in ['posterior_ridge','posterior_target','posterior_frozen_ridge','unfitted_frozen','classifier']:
  try:
   base=Pipeline([('scale',StandardScaler()),('reg',Ridge())])
   if mode=='posterior_target':base=TransformedTargetRegressor(regressor=Ridge())
   if mode=='posterior_frozen_ridge':base=FrozenEstimator(Ridge().fit(raw[:10,:3],oldy))
   if mode=='unfitted_frozen':base=FrozenEstimator(Ridge())
   if mode=='classifier':base=Pipeline([('reg',LogisticRegression())])
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');IterativeImputer(estimator=base,missing_values=-99,max_iter=1,sample_posterior=mode.startswith('posterior')).fit_transform(x)
  except (ValueError,TypeError,AttributeError) as error:report['source_guards'][mode]=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(mode+' Source unexpectedly accepted')
 maximum=0.
 for kind in range(12):
  for seed,variant,prefit in itertools.product([0,42],range(2),range(2)):
   for posterior in ([0,1] if kind in [1,2,3,4,7,8,9,10] else [0]):
    neighbors=2 if variant else 3;oldx=x[:10,1:1+neighbors].copy();oldx[oldx==-99]=0
    if kind==9:oldx[2,0]=-99;oldx[5,1]=-99
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');prototype=estimator(kind,seed,oldx,oldy);before=None;probe=[]
     if prefit:
      prototype.fit(oldx,oldy);before=prototype.predict(oldx)
      if kind==9:
       mean,std=prototype.predict(oldx,return_std=True);follow=prototype.predict(oldx);probe=[mean,std,follow]
     model=IterativeImputer(estimator=prototype,missing_values=-99,max_iter=3,tol=0,random_state=seed,sample_posterior=bool(posterior),**(dict(n_nearest_features=2,imputation_order='random',add_indicator=True) if variant else {}))
     z=model.fit_transform(x);first=model.transform(q);second=model.transform(q)
     parts=[[model.n_iter_,model.n_features_with_missing_,len(model.imputation_sequence_)],z,first,second]
     for record in model.imputation_sequence_:parts.append([record.feat_idx,len(record.neighbor_feat_idx),*record.neighbor_feat_idx])
     if prefit:
      after=prototype.predict(oldx)
      if kind!=9:np.testing.assert_array_equal(before,after)
      parts.extend([before,after,*probe])
    expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);name=f'kind{kind}_seed{seed}_variant{variant}_prefit{prefit}_posterior{posterior}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
    source=folder/'input.txt';source.write_text(' '.join(map(str,[kind,seed,variant,prefit,posterior]))+'\n');np.savetxt(folder/'source.txt',expected)
    proc=subprocess.run([str(a.driver.resolve()),str(source.resolve())],capture_output=True,text=True,timeout=120);(folder/'actual.txt').write_text(proc.stdout+proc.stderr)
    assert proc.returncode==0,(name,proc.stdout,proc.stderr)
    actual=np.fromstring(proc.stdout,sep=' ');assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
    error=float(np.max(abs(actual-expected),initial=0));maximum=max(maximum,error)
    np.testing.assert_allclose(actual,expected,rtol=2e-8,atol=2e-9,err_msg=name);np.testing.assert_array_equal(actual[:3],expected[:3])
    report['cases'].append(dict(name=name,maximum_absolute_error=error,warnings=[str(v.message) for v in caught]));save()
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in report['source_inputs'].items())
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save();print(f'{len(report["cases"])} composed imputer configurations PASS; max error {maximum:.3g}',flush=True)
if __name__=='__main__':main()
