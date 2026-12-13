"""Stateful transformed-target prediction and search versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GridSearchCV
from sklearn.exceptions import NotFittedError
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def expand(values):return np.column_stack([values,np.prod(values,axis=1)**2])
def contract(values):return values[:,:max(1,values.shape[1]-1)]
def target_of(model):
 if isinstance(model,TransformedTargetRegressor):return model
 if isinstance(model,FrozenEstimator):return target_of(model.estimator)
 return target_of(model.steps[-1][1])

def reference(cfg):
 kind,seed,posterior,rank,mode=cfg
 x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,25)])
 y=5+x[:,0]-.7*x[:,1]+x[:,2];ym=np.column_stack([y,3+x[:,1]+.2*x[:,3]])
 for i in range(1,25):
  if i%3==0:x[i-1,0]=-99
  if i%4==0:x[i-1,2]=-99
 observed=y if rank==1 else y[:,None] if rank==2 else ym
 query=csr_matrix(x[:9]) if kind==8 else x[:9];train=csr_matrix(x) if kind==8 else x;w=1+.1*np.arange(1,10)
 prefix=StandardScaler(with_mean=False) if kind==8 else IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=bool(posterior),random_state=seed)
 base=Pipeline([('impute',prefix),('reg',Ridge(alpha=.5,solver='lsqr',tol=1e-12))])
 if kind==2:base=TransformedTargetRegressor(regressor=base,transformer=StandardScaler())
 args={'transformer':StandardScaler()} if mode==0 else {'func':np.log1p,'inverse_func':np.expm1} if mode==1 else {'func':expand,'inverse_func':contract}
 if kind==10:base=Ridge(alpha=.5,solver='lsqr',tol=1e-12)
 if kind in [9,10]:base=FrozenEstimator(base.fit(train,expand(observed[:,None] if rank==1 else observed) if mode==2 else observed))
 target=TransformedTargetRegressor(regressor=base,**args)
 if kind in [3,7]:model=Pipeline([('target',target)])
 elif kind==5:model=Pipeline([('fixed',FrozenEstimator(target.fit(train,observed)))])
 else:model=target
 if kind in [6,7]:
  axis='regressor__reg__alpha' if kind==6 else 'target__regressor__reg__alpha'
  scoring='neg_mean_squared_error' if mode==0 else None if mode==1 else {'first':'neg_mean_squared_error','second':'neg_root_mean_squared_error'}
  names=['score'] if mode!=2 else ['first','second']
  model=GridSearchCV(model,{axis:[.25,1.]},cv=3,return_train_score=True,scoring=scoring,refit=True if mode!=2 else 'first').fit(train,observed)
  fitted=target_of(model.best_estimator_)
 else:
  model.fit(train,observed)
  if kind==4:model=FrozenEstimator(model)
  fitted=target_of(model)
 columns=1 if rank in [1,2] else 2
 parts=[[1 if rank==1 else 2,columns,columns+int(mode==2),4]]
 if kind in [6,7]:
  cv=model.cv_results_
  for name in names:
   suffix='score' if len(names)==1 else name
   parts.extend([np.column_stack([cv[f'split{j}_test_{suffix}'] for j in range(3)]),cv['mean_test_'+suffix],cv['std_test_'+suffix],cv['rank_test_'+suffix],np.column_stack([cv[f'split{j}_train_{suffix}'] for j in range(3)])])
  parts.append([model.best_index_,model.best_score_]);parts.extend([model.predict(query),[model.score(query,observed[:9])],model.predict(query)])
 else:parts.extend([model.predict(query),fitted.regressor_.predict(query),[model.score(query,observed[:9],sample_weight=w)],model.predict(query)])
 return np.concatenate([np.asarray(p).ravel(order='F') for p in parts])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [TransformedTargetRegressor,Pipeline,IterativeImputer,StandardScaler,Ridge,FrozenEstimator,GridSearchCV]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],source_rejections=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 try:TransformedTargetRegressor().predict([[1.,2.]])
 except NotFittedError:report['source_rejections'].append('unfitted')
 else:raise AssertionError('Source accepted unfitted target prediction')
 probe=TransformedTargetRegressor(regressor=Pipeline([('impute',IterativeImputer(missing_values=-99,max_iter=1,random_state=0)),('reg',Ridge())])).fit([[1.,2.],[-99.,3.],[3.,4.],[4.,5.]],[1.,2.,3.,4.])
 try:probe.predict(csr_matrix([[1.,2.]]))
 except TypeError:report['source_rejections'].append('sparse_iterative_input')
 else:raise AssertionError('Source accepted sparse iterative input')
 configs=list(itertools.product(range(1,11),[0,42],[0,1],[1,2,3],range(3)))
 for index,cfg in enumerate(configs,1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');expected=reference(cfg)
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught]);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   finite=np.isfinite(expected)&np.isfinite(actual);case['max_difference']=float(np.max(abs(actual[finite]-expected[finite]),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=case['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'mutable target cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
