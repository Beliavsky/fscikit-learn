"""Stateful chained-imputation compositions against sklearn 1.6.1."""
from pathlib import Path
import argparse,copy,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
import scipy.sparse as sp
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer,SimpleImputer
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def copied_score(model,x,y=None):
 return -np.mean(copy.deepcopy(model).transform(x)**2)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,SimpleImputer,Pipeline,FeatureUnion,ColumnTransformer,StandardScaler,Ridge,LogisticRegression,DecisionTreeClassifier,GridSearchCV]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],source_guards=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 configs=list(itertools.product(range(1,14),[0,42],[0,1],[0,1]))
 for index,cfg in enumerate(configs,1):
  kind,seed,variant,posterior=cfg
  x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,25)])
  y=x[:,0]-.7*x[:,1]+x[:,2];labels=(y>0).astype(int);ym=np.column_stack([y,x[:,1]+.2*x[:,3]])
  multi=np.array([[i%2,(i//2)%2 if kind==10 else i%3] for i in range(1,25)])
  for i in range(1,25):
   if i%3==0:x[i-1,0]=-99.
   if i%4==0:x[i-1,2]=-99.
  if variant:x[:,3]=-99.
  q=x[:7].copy();w=1.+np.arange(1,8)*.1
  kwargs=dict(missing_values=-99,max_iter=2,tol=0,random_state=seed,sample_posterior=bool(posterior))
  if variant:kwargs.update(initial_strategy='constant',fill_value=.25,add_indicator=True,imputation_order='random',n_nearest_features=2)
  imputer=IterativeImputer(**kwargs);names=[];parts=[];z=a=b=None
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if kind in [1,2,8]:
    graph=Pipeline([('impute',imputer)])
    if kind==2:graph=Pipeline([('nested',graph)])
    if kind==8:
     search=GridSearchCV(graph,{'impute__max_iter':[0,2]},cv=3,scoring=copied_score).fit(x,y)
     parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],[search.best_index_,search.best_score_]]
     a=search.transform(q);b=search.transform(q)
    else:z=graph.fit_transform(x);a=graph.transform(q);b=graph.transform(q);names=graph.get_feature_names_out()
   elif kind==3:
    graph=FeatureUnion([('impute',imputer),('simple',SimpleImputer(missing_values=-99))],transformer_weights={'impute':2.,'simple':.5})
    z=graph.fit_transform(x);a=graph.transform(q);b=graph.transform(q);names=graph.get_feature_names_out()
   elif kind in [12,13]:
    prototype=Pipeline([('impute',imputer)]) if kind==12 else FeatureUnion([('impute',imputer),('simple',SimpleImputer(missing_values=-99))])
    prototype.fit(x);prototype.transform(q);prototype.transform(q)
    graph=ColumnTransformer([('nested',prototype,[0,2,3])])
    z=graph.fit_transform(x);a=graph.transform(q);b=graph.transform(q);names=graph.get_feature_names_out()
   elif kind==4:
    graph=ColumnTransformer([('impute',imputer,[0,2,3])],remainder='passthrough')
    z=graph.fit_transform(x);a=graph.transform(q);b=graph.transform(q);names=graph.get_feature_names_out()
   else:
    tail=LogisticRegression(solver='lbfgs',C=.7,tol=1e-10,max_iter=300) if kind==7 else DecisionTreeClassifier(max_depth=3,random_state=seed) if kind in [10,11] else Ridge(alpha=.5,solver='lsqr',tol=1e-12)
    graph=Pipeline([('impute',imputer),('tail',tail)])
    if kind==6:graph=Pipeline([('scale',StandardScaler(with_mean=False,with_std=False)),('nested',graph)])
    if kind==7:
     graph.fit(x,labels);predicted=graph.predict(q);a=graph.predict_proba(q);b=graph.predict_log_proba(q);decision=graph.decision_function(q);score=graph.score(q,labels[:7],sample_weight=w)
     parts=[predicted,decision,[score]]
    elif kind==9:
     graph.fit(x,ym);a=graph.predict(q);score=graph.score(q,ym[:7],sample_weight=w);b=graph.predict(q);parts=[[score]]
    elif kind in [10,11]:
     graph.fit(x,multi);predicted=graph.predict(q);prob=graph.predict_proba(q);logprob=graph.predict_log_proba(q)
     parts=[predicted,*prob,*logprob]
     if kind==10:parts.append([graph.score(q,multi[:7],sample_weight=w)])
    else:
     graph.fit(x,y);first=graph.predict(q);score=graph.score(q,y[:7],sample_weight=w);last=graph.predict(q);parts=[first,[score],last]
  for value in [z,a,b]:
   if value is not None:parts.append(value)
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  lines=proc.stdout.splitlines();actual_names=[line[5:] for line in lines if line.startswith('NAME ')];actual=np.fromstring(' '.join(line for line in lines if not line.startswith('NAME ')),sep=' ')
  record=dict(case=index,configuration=cfg,names=list(names),warnings=[str(w.message) for w in caught]);report['cases'].append(record)
  if proc.returncode or actual.shape!=expected.shape or actual_names!=list(names):report['failures'].append(dict(case=index,reason='native failure, shape or names',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   finite=np.isfinite(actual)&np.isfinite(expected);record['max_difference']=float(np.max(abs(actual[finite]-expected[finite]),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=record['max_difference']))
  if index%10==0:save()
 rejected=Pipeline([('impute',IterativeImputer(missing_values=-99,max_iter=0)),('tree',DecisionTreeClassifier(max_depth=3))]).fit(x,multi)
 for label,action in [('multiclass_multioutput_score',lambda:rejected.score(q,multi[:7],sample_weight=w)),('sparse',lambda:Pipeline([('impute',IterativeImputer())]).fit_transform(sp.csr_matrix(x))),('weights',lambda:Pipeline([('impute',IterativeImputer())]).fit_transform(x,impute__sample_weight=np.ones(24)))]:
  try:action()
  except (ValueError,TypeError) as error:report['source_guards'].append(dict(case=label,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+label)
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
