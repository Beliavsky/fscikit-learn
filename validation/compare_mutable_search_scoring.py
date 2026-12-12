"""Stateful search scoring and processed-response reuse versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scaled_mse(y,prediction):return 1.5*np.mean((y-prediction)**2)
def mean_response(y,prediction,pos_label):return np.mean(prediction)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,Pipeline,Ridge,LogisticRegression,DecisionTreeClassifier,GridSearchCV]}
 from sklearn.metrics import _scorer
 sources.add(_scorer.__file__)
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 configs=[(model,mode,seed,posterior,train) for model in range(1,5) for mode in (range(6) if model==2 else range(4)) for seed,posterior,train in itertools.product([0,42],[0,1],[0,1])]
 for index,cfg in enumerate(configs,1):
  model,mode,seed,posterior,train=cfg
  x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,37)])
  y=x[:,0]-.7*x[:,1]+x[:,2];labels=(y>0).astype(int);ym=np.column_stack([y,x[:,1]+.2*x[:,3]]);multi=np.array([[i%2,(i//2)%2] for i in range(1,37)])
  target={1:y,2:labels,3:ym,4:multi}[model]
  for i in range(1,37):
   if i%3==0:x[i-1,0]=-99.
   if i%4==0:x[i-1,2]=-99.
  tail=LogisticRegression(solver='lbfgs',C=.7,tol=1e-10,max_iter=300) if model==2 else DecisionTreeClassifier(max_depth=3,random_state=seed) if model==4 else Ridge(alpha=.5,solver='lsqr',tol=1e-12)
  graph=Pipeline([('impute',IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=bool(posterior),random_state=seed)),('tail',tail)])
  refit=True;names=['score']
  if mode==0:scoring=None
  elif mode==1:scoring='neg_log_loss' if model in [2,4] else 'neg_mean_squared_error'
  elif mode==2:
   scoring={'first':'neg_log_loss','second':'roc_auc'} if model in [2,4] else {'first':'neg_mean_squared_error','second':'neg_root_mean_squared_error'};refit='first';names=list(scoring)
  elif mode==3:
   scoring={'first':'accuracy','second':'roc_auc','third':'average_precision'} if model in [2,4] else {'first':'r2','second':'neg_mean_absolute_error','third':make_scorer(scaled_mse,greater_is_better=False)};refit='first';names=list(scoring)
  else:
   scoring={'first':make_scorer(mean_response,response_method='predict_proba',pos_label=mode-4),'second':make_scorer(mean_response,response_method='predict_proba',pos_label=5-mode)};refit='second';names=list(scoring)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   search=GridSearchCV(graph,{'impute__max_iter':[1,2]},cv=3,scoring=scoring,refit=refit,return_train_score=bool(train)).fit(x,target)
   parts=[]
   for name in names:
    suffix='score' if len(names)==1 else name
    parts.extend([np.column_stack([search.cv_results_[f'split{j}_test_{suffix}'] for j in range(3)]),search.cv_results_[f'mean_test_{suffix}'],search.cv_results_[f'std_test_{suffix}'],search.cv_results_[f'rank_test_{suffix}']])
    if train:parts.extend([np.column_stack([search.cv_results_[f'split{j}_train_{suffix}'] for j in range(3)]),search.cv_results_[f'mean_train_{suffix}'],search.cv_results_[f'std_train_{suffix}']])
   parts.append([search.best_index_,search.best_score_])
   first=search.predict(x[:9]);score=search.score(x[:9],target[:9]);parts.extend([first,[score]])
   if model==2:parts.extend([search.predict_proba(x[:9]),search.decision_function(x[:9])])
   elif model in [1,3]:parts.append(search.predict(x[:9]))
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True,timeout=60);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');record=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught]);report['cases'].append(record)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   finite=np.isfinite(actual)&np.isfinite(expected);record['max_difference']=float(np.max(abs(actual[finite]-expected[finite]),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=record['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
