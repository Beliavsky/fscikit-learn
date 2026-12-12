"""Live frozen predictor state versus sklearn 1.6.1; no RNG-copy replay."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from scipy.sparse import csr_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reference(cfg):
 kind,seed,posterior,variant=cfg
 x=np.array([[np.sin(.17*i*j)+.03*j for j in range(1,5)] for i in range(1,25)])
 y=x[:,0]-.7*x[:,1]+x[:,2];ym=np.column_stack([y,x[:,1]+.2*x[:,3]]);labels=(y>0).astype(int)
 multi=np.array([[i%2,(i//2)%2] for i in range(1,25)])
 if kind==8:multi[:,1]=np.arange(1,25)%3
 for i in range(1,25):
  if i%3==0:x[i-1,0]=-99
  if i%4==0:x[i-1,2]=-99
 if variant and kind!=12:x[:,3]=-99
 q=x[:9];w=1+.1*np.arange(1,10)
 prefix=StandardScaler(with_mean=False) if kind==12 else IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=bool(posterior),random_state=seed,initial_strategy='constant' if variant else 'mean',fill_value=.25 if variant else None,add_indicator=bool(variant))
 if kind in [4,5,11]:tail=LogisticRegression(C=.7,solver='lbfgs',tol=1e-10,max_iter=300);target=labels
 elif kind in [7,8]:tail=DecisionTreeClassifier(max_depth=3,random_state=seed);target=multi
 elif kind==9:tail=PCA(n_components=2,svd_solver='full');target=None
 else:tail=Ridge(alpha=.5,solver='lsqr',tol=1e-12);target=ym if kind==6 else y
 child=Pipeline([('prefix',prefix),('tail',tail)]).fit(csr_matrix(x) if kind==12 else x,target)
 frozen=FrozenEstimator(child);nested=FrozenEstimator(frozen);frozen.fit('ignored',-1,sample_weight=-99)
 classes=getattr(child,'classes_',None);parts=[]
 if isinstance(classes,np.ndarray):parts.extend([[len(classes)],classes,[-1]])
 elif classes is not None:
  parts.extend([[-1],[len(classes)]])
  for values in classes:parts.extend([[len(values)],values])
 else:parts.append([-1,-1])
 if kind in [3,5,10,11,12,13]:outer=Pipeline([('fixed',frozen)]).fit(csr_matrix(x) if kind==12 else x,labels if kind in [5,11] else y)
 if kind in [1,2,3,12]:
  parts.extend([frozen.predict(csr_matrix(q) if kind==12 else q),child.predict(q)])
  model=nested if kind==2 else outer if kind in [3,12] else frozen
  parts.extend([model.predict(q),[model.score(q,y[:9],sample_weight=w)]])
 elif kind in [4,5]:
  parts.extend([frozen.predict(q),child.predict_proba(q)])
  model=outer if kind==5 else nested
  parts.extend([model.predict_proba(q),model.predict_log_proba(q),model.decision_function(q),[model.score(q,labels[:9],sample_weight=w)]])
 elif kind==6:parts.extend([frozen.predict(q),child.predict(q),[nested.score(q,ym[:9],sample_weight=w)],nested.predict(q)])
 elif kind in [7,8]:
  parts.append(frozen.predict(q));parts.extend(frozen.predict_proba(q));parts.extend(nested.predict_log_proba(q))
  if kind==7:parts.append([frozen.score(q,multi[:9],sample_weight=w)])
 elif kind==9:parts.extend([frozen.score_samples(q),[nested.score(q)],child.score_samples(q)])
 else:
  scoring=None;refit=True;names=['score']
  if variant or kind==11:
   scoring={'first':'neg_log_loss','second':'roc_auc'} if kind==11 else {'first':'neg_mean_squared_error','second':'neg_root_mean_squared_error'}
   refit='first';names=list(scoring)
  model=GridSearchCV(outer,{},cv=3,return_train_score=True,scoring=scoring,refit=refit).fit(x,labels if kind==11 else y)
  cv=model.cv_results_
  for name in names:
   suffix='score' if len(names)==1 else name
   parts.extend([np.column_stack([cv[f'split{j}_test_{suffix}'] for j in range(3)]),cv['mean_test_'+suffix],cv['std_test_'+suffix],cv['rank_test_'+suffix],np.column_stack([cv[f'split{j}_train_{suffix}'] for j in range(3)])])
  parts.append([model.best_index_,model.best_score_]);parts.append(model.predict(q));parts.append([model.score(q,labels[:9] if kind==11 else y[:9])])
  if kind==11:parts.append(model.predict_proba(q))
 return np.concatenate([np.asarray(p).ravel(order='F') for p in parts])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [IterativeImputer,FrozenEstimator,Pipeline,Ridge,LogisticRegression,DecisionTreeClassifier,PCA,StandardScaler,GridSearchCV]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],native_rejections=[],source_rejections=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 probe=FrozenEstimator(Ridge().fit([[0.],[1.],[2.],[3.]],[0.,1.,2.,3.]))
 assert probe.set_params() is None
 try:GridSearchCV(probe,{},cv=2,error_score='raise').fit([[0.],[1.],[2.],[3.]],[0.,1.,2.,3.])
 except AttributeError as error:report['source_rejections'].append(dict(case='direct_frozen_grid',message=str(error)))
 else:raise AssertionError('Source unexpectedly accepted direct frozen search')
 configs=list(itertools.product(range(1,13),[0,42],[0,1],range(2)))
 for index,cfg in enumerate(configs,1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');expected=reference(cfg)
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True,timeout=60);Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  actual=np.fromstring(proc.stdout,sep=' ');case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught]);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   finite=np.isfinite(expected)&np.isfinite(actual);case['max_difference']=float(np.max(abs(expected[finite]-actual[finite]),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=case['max_difference']))
  if index%10==0:save()
 for seed,posterior,variant in itertools.product([0,42],[0,1],range(2)):
  input_path=out/f'direct_frozen_{seed}_{posterior}_{variant}.txt';input_path.write_text(f'13 {seed} {posterior} {variant}\n')
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True,timeout=60)
  output=proc.stdout+proc.stderr;input_path.with_suffix('.log').write_text(output)
  assert proc.returncode!=0 and 'set_params return bug' in output,(seed,posterior,variant,output)
  assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,output
  report['native_rejections'].append(dict(seed=seed,posterior=posterior,variant=variant,case='direct_frozen_search'))
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(configs),'frozen mutable predictor cases',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
