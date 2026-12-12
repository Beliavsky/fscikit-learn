"""Frozen live-reference imputation/composition versus installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.exceptions import NotFittedError
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reference(cfg):
 kind,seed,posterior,variant=cfg
 x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,25)])
 y=x[:,0]-.7*x[:,1]+x[:,2]
 for i in range(1,25):
  if i%3==0:x[i-1,0]=-99
  if i%4==0:x[i-1,2]=-99
 if variant==2:x[:,3]=-99
 xf=x.copy();xf[xf!=-99]+=.15;q=x[:9]
 imp=IterativeImputer(missing_values=-99,max_iter=0 if variant==1 else 2,tol=0,
  random_state=seed,sample_posterior=bool(posterior),add_indicator=variant in [1,2],
  initial_strategy='constant' if variant==2 else 'mean',fill_value=.25 if variant==2 else None).fit(pd.DataFrame(x,columns=[c*220 for c in 'abcd']) if variant==3 else x)
 frozen=FrozenEstimator(imp);frozen.fit('ignored',-1,sample_weight=-99)
 assert clone(frozen) is frozen
 parts=[frozen.transform(q),clone(frozen).transform(q),imp.transform(q)]
 reg=Ridge(alpha=.5,solver='lsqr',tol=1e-12)
 if kind in [1,2]:
  model=frozen if kind==1 else FrozenEstimator(frozen)
  model.fit(None,None);parts.extend([model.transform(xf),model.transform(q),model.transform(q)])
  names=model.get_feature_names_out()
 elif kind in [3,9]:
  model=Pipeline([('fixed',frozen),('ridge',reg)])
  if kind==3:model.fit(xf,y)
  else:
   model=GridSearchCV(model,{'ridge__alpha':[.5,1.5]},cv=3,return_train_score=True,scoring='neg_mean_squared_error').fit(xf,y)
   cv=model.cv_results_;parts.extend([np.column_stack([cv[f'split{j}_test_score'] for j in range(3)]),cv['mean_test_score'],cv['std_test_score'],cv['rank_test_score'],np.column_stack([cv[f'split{j}_train_score'] for j in range(3)]),[model.best_index_,model.best_score_]])
  parts.extend([model.predict(q),[model.score(q,y[:9])],model.predict(q)])
  names=frozen.get_feature_names_out()
 elif kind in [4,7]:
  model=FeatureUnion([('left',frozen if kind==4 else clone(imp)),('right',frozen if kind==4 else clone(imp))],transformer_weights={'left':2.,'right':.5})
  if kind==4:parts.extend([model.fit_transform(xf),model.transform(q),model.transform(q)])
  else:
   model.fit(x);frozen.set_params(estimator=model);frozen.fit(None,None)
   parts.extend([frozen.transform(xf),frozen.transform(q),frozen.transform(q)])
  names=model.get_feature_names_out()
 elif kind in [5,8]:
  model=ColumnTransformer([('left',frozen if kind==5 else clone(imp),[0,1,2,3]),('right',frozen if kind==5 else clone(imp),[3,2,1,0])])
  if kind==5:parts.extend([model.fit_transform(xf),model.transform(q),model.transform(q)])
  else:
   model.fit(x);frozen.set_params(estimator=model);frozen.fit(None,None)
   parts.extend([frozen.transform(xf),frozen.transform(q),frozen.transform(q)])
  names=model.get_feature_names_out()
 else:
  model=Pipeline([('impute',clone(imp))]).fit(x)
  frozen.set_params(estimator=model);frozen.fit(None,None)
  parts.extend([frozen.transform(xf),frozen.transform(q),frozen.transform(q)])
  names=frozen.get_feature_names_out()
 parts.extend([frozen.transform(q),[frozen.n_features_in_,imp.n_iter_,int(hasattr(frozen,'fit_transform'))]])
 return np.concatenate([np.asarray(p).ravel(order='F') for p in parts]),list(names)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,FrozenEstimator,Pipeline,FeatureUnion,ColumnTransformer,Ridge,GridSearchCV,clone]}
 report=dict(status='running',sklearn=sklearn.__version__,pandas=pd.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],source_rejections=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 try:FrozenEstimator(IterativeImputer()).fit(None,None)
 except NotFittedError:report['source_rejections'].append('unfitted')
 else:raise AssertionError('Source accepted unfitted frozen imputer')
 fixture=FrozenEstimator(IterativeImputer(missing_values=-99,max_iter=0).fit(np.array([[1.,2.],[-99,3.]])))
 assert not hasattr(fixture,'fit_transform');report['source_rejections'].append('fit_transform_unavailable')
 try:fixture.transform(csr_matrix([[1.,2.]]))
 except TypeError:report['source_rejections'].append('sparse')
 else:raise AssertionError('Source accepted sparse iterative input')
 configs=list(itertools.product(range(1,10),[0,42],[0,1],range(3)))+[(kind,seed,posterior,3) for kind,seed,posterior in itertools.product([1,2],[0,42],[0,1])]
 for index,cfg in enumerate(configs,1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');expected,names=reference(cfg)
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n')
  np.savetxt(str(prefix)+'_source.txt',expected);Path(str(prefix)+'_names.json').write_text(json.dumps(names))
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True,timeout=60)
  Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  lines=proc.stdout.splitlines();actual_names=[line[1:] for line in lines if line.startswith('#')]
  actual=np.fromstring(' '.join(line for line in lines if not line.startswith('#')),sep=' ')
  case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught]);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape or actual_names!=names:
   report['failures'].append(dict(case=index,reason='native failure, shape or names',returncode=proc.returncode,expected_size=len(expected),actual_size=len(actual),expected_names=names,actual_names=actual_names))
  else:
   finite=np.isfinite(expected)&np.isfinite(actual);case['max_difference']=float(np.max(abs(actual[finite]-expected[finite]),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=case['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'frozen iterative cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
