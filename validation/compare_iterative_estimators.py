"""Custom chained-imputation regressors versus installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge,LinearRegression,ElasticNet,BayesianRidge,ARDRegression,SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
classes=[Ridge,KNeighborsRegressor,DecisionTreeRegressor,ExtraTreesRegressor,RandomForestRegressor,DummyRegressor,LinearRegression,ElasticNet,SVR,SGDRegressor,BayesianRidge,ARDRegression,GaussianProcessRegressor]

def estimator(kind,seed):
 return [lambda:Ridge(alpha=.3,solver='lsqr',tol=1e-12),lambda:KNeighborsRegressor(n_neighbors=3),lambda:DecisionTreeRegressor(max_depth=3,random_state=seed),
  lambda:ExtraTreesRegressor(n_estimators=7,max_depth=3,random_state=seed,warm_start=True),lambda:RandomForestRegressor(n_estimators=7,max_depth=3,random_state=seed,warm_start=True),
  lambda:DummyRegressor(),lambda:LinearRegression(),lambda:ElasticNet(alpha=.02,l1_ratio=.3,tol=1e-10,max_iter=5000,warm_start=True),
  lambda:SVR(C=2,gamma=.5,epsilon=.02),lambda:SGDRegressor(eta0=.01,learning_rate='constant',max_iter=20,tol=None,shuffle=False,random_state=seed,warm_start=True),
  lambda:BayesianRidge(tol=1e-6),lambda:ARDRegression(tol=1e-6),lambda:GaussianProcessRegressor(kernel=RBF(1.),optimizer=None,alpha=1e-3)][kind-1]()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,*classes]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 configs=[(kind,seed,variant,prefit,0) for kind in range(1,14) for seed,variant,prefit in itertools.product([0,42],[0,1],[0,1])]
 configs += [(kind,seed,1,prefit,1) for kind,seed,prefit in itertools.product([6,11,12,13],[0,42],[0,1])]
 configs += [(kind,0,2,0,0) for kind in range(1,14)]
 for index,cfg in enumerate(configs,1):
  kind,seed,variant,prefit,posterior=cfg
  x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,19)])
  for i in range(1,19):
   if i%3==0:x[i-1,0]=-99.
   if i%4==0:x[i-1,2]=-99.
  q=x[:6].copy();q[q!=-99]+=.13
  oldx=x[:10,1:3].copy();oldx[oldx==-99]=0.;oldy=x[:10,1].copy()
  prototype=estimator(kind,seed);before=None
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if prefit:prototype.fit(oldx,oldy);before=prototype.predict(oldx)
   model=IterativeImputer(estimator=prototype,missing_values=-99,max_iter=0 if variant==2 else 3,tol=0,random_state=seed,sample_posterior=bool(posterior),n_nearest_features=2 if variant==1 else None,imputation_order='random' if variant==1 else 'ascending',add_indicator=variant==1)
   z=model.fit_transform(x);a=model.transform(q);b=model.transform(q)
  parts=[[model.n_iter_,getattr(model,'n_features_with_missing_',0),len(model.imputation_sequence_)],z,a,b]
  for record in model.imputation_sequence_:parts.append([record.feat_idx,len(record.neighbor_feat_idx),*record.neighbor_feat_idx])
  if prefit:
   after=prototype.predict(oldx);np.testing.assert_array_equal(before,after);parts.extend([before,after])
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts])
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n')
  np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True)
  Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ')
  record=dict(case=index,configuration=cfg,estimator=classes[kind-1].__name__,warnings=[str(w.message) for w in caught],input_sha256=sha(input_path));report['cases'].append(record)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,actual_size=len(actual),source_size=len(expected)))
  else:
   record['max_difference']=float(np.max(abs(actual-expected),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=record['max_difference']))
  if index%10==0:save()
 try:IterativeImputer(estimator=Ridge(),sample_posterior=True,missing_values=-99).fit_transform(x)
 except TypeError as error:report['source_posterior_rejection']=type(error).__name__
 else:raise AssertionError('Source accepted Ridge posterior')
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save()
 print(report['status'],len(configs),'configurations',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
