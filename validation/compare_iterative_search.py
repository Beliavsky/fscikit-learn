"""IterativeImputer typed controls, long names and owned search transforms."""
from pathlib import Path
import argparse,copy,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import pandas as pd
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge,BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def copied_score(model,x,y=None):
 mapped=copy.deepcopy(model).transform(x)
 return -np.mean(mapped**2)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,Ridge,BayesianRidge,KNeighborsRegressor,ExtraTreesRegressor,GridSearchCV]}
 report=dict(status='running',sklearn=sklearn.__version__,pandas=pd.__version__,source_hashes={p:sha(p) for p in sources},cases=[],failures=[],source_guards=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 configs=[(1,base,variant,seed) for base in range(5) for variant in range(6) if variant!=3 or base in [0,4] for seed in [0,42]]
 configs += [(2,base,variant,seed) for base in range(5) for variant in ([0,3] if base in [0,4] else [0,1]) for seed in [0,42]]
 for index,cfg in enumerate(configs,1):
  kind,base,variant,seed=cfg;marker=-99. if variant==1 else np.nan
  x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,19)]);y=x[:,1].copy()
  for i in range(1,19):
   if i%3==0:x[i-1,0]=marker
   if i%4==0:x[i-1,2]=marker
  if variant==2:x[:,3]=marker
  q=x[:6].copy()
  estimator=[lambda:None,lambda:Ridge(alpha=.3,solver='lsqr',tol=1e-12),lambda:KNeighborsRegressor(n_neighbors=3),lambda:ExtraTreesRegressor(n_estimators=5,max_depth=3,random_state=seed),lambda:BayesianRidge(alpha_1=.01)][base]()
  kwargs=dict(estimator=estimator,missing_values=marker,max_iter=2,tol=0,random_state=seed,fill_value=None,n_nearest_features=None,min_value=np.full(4,-2.),max_value=np.full(4,2.))
  if variant==1:kwargs.update(initial_strategy='median',imputation_order='descending',n_nearest_features=2,add_indicator=True,skip_complete=True)
  elif variant==2:kwargs.update(initial_strategy='constant',fill_value=.25,keep_empty_features=True,imputation_order='random',n_nearest_features=1)
  elif variant==3:kwargs.update(sample_posterior=True,add_indicator=True)
  elif variant==4:kwargs.update(max_iter=0,min_value=-2.,max_value=2.)
  model=IterativeImputer(**kwargs);names=[]
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if kind==1:
    data=pd.DataFrame(x,columns=[letter*220 for letter in 'abcd']) if variant==5 else x
    query=pd.DataFrame(q,columns=data.columns) if variant==5 else q
    z=model.fit_transform(data);a=model.transform(query);b=model.transform(q);names=model.get_feature_names_out()
    parts=[[model.n_iter_,getattr(model,'n_features_with_missing_',0),len(model.imputation_sequence_)],z,a,b]
   else:
    key,values={0:('max_iter',[0,2]),1:('estimator__alpha',[.1,1.]),2:('estimator__n_neighbors',[1,3]),3:('estimator__n_estimators',[3,5]),4:('estimator__alpha_1',[1e-6,.01])}[base]
    search=GridSearchCV(model,{key:values},cv=3,scoring=copied_score).fit(x,y)
    a=search.transform(q);b=search.transform(q)
    parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],[search.best_index_,search.best_score_],a,b]
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts])
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  lines=proc.stdout.splitlines();actual_names=[line[5:] for line in lines if line.startswith('NAME ')];actual=np.fromstring(' '.join(line for line in lines if not line.startswith('NAME ')),sep=' ')
  record=dict(case=index,configuration=cfg,names=list(names),warnings=[str(w.message) for w in caught]);report['cases'].append(record)
  if proc.returncode or actual.shape!=expected.shape or actual_names!=list(names):report['failures'].append(dict(case=index,reason='native failure, shape or names',returncode=proc.returncode))
  else:
   record['max_difference']=float(np.max(abs(actual-expected),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=record['max_difference']))
  if index%10==0:save()
 named=IterativeImputer(max_iter=0).fit(pd.DataFrame([[1.,2.],[3.,np.nan]],columns=['a','b']))
 for label,action in [('wrong_names',lambda:named.get_feature_names_out(['bad','b'])),('name_count',lambda:named.transform(pd.DataFrame([[1.]],columns=['a']))),('zero_neighbors',lambda:IterativeImputer(n_nearest_features=0).fit(x)),('long_order',lambda:IterativeImputer(imputation_order='ascending_extra_suffix').fit(x)),('weights',lambda:IterativeImputer().fit(x,sample_weight=np.ones(18)))]:
  try:action()
  except (ValueError,TypeError) as error:report['source_guards'].append(dict(case=label,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+label)
 assert all(sha(p)==h for p,h in report['source_hashes'].items())
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
