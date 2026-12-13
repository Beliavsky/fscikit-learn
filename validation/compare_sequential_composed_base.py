"""SequentialFeatureSelector composed bases against unmodified sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn import config_context
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import KFold
from sklearn.metrics import get_scorer
from scipy.sparse import csr_matrix,csc_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def unweighted_default(model,x,y):
 return model.score(x,y)

def configurations():
 for task,seed,prefix,backward,scorer in itertools.product(range(4),[0,42],range(3),range(2),range(3)):
  for storage in (range(3) if prefix==0 else [0]):yield task,seed,prefix,backward,storage,scorer,0
 for task,prefix,scorer,weighted in itertools.product(range(4),[0,2],range(3),[1,2]):
  yield task,42,prefix,0,0,scorer,weighted

def reference(cfg):
 task,seed,prefix,backward,storage,scorer,weighted=cfg
 x=np.array([[np.sin(i*j*.71)+np.cos(i*(j+1)*.19) for j in range(1,5)] for i in range(1,31)])
 ym=np.column_stack([3*x[:,1]-x[:,3],-x[:,1]+4*x[:,3]])
 y=ym[:,0] if task==0 else (ym[:,0]>0).astype(int) if task==1 else ym if task==2 else (ym>0).astype(int)
 if prefix:
  for i in range(1,31):
   if i%4==0:x[i-1,0]=-99
   if i%5==0:x[i-1,2]=-99
 preprocess=StandardScaler(with_mean=False) if prefix==0 else IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=prefix==2,random_state=seed)
 tail=Ridge(alpha=.5,solver='lsqr',tol=1e-12) if task in [0,2] else LogisticRegression(C=.8,solver='lbfgs',tol=1e-10,max_iter=500) if task==1 else DecisionTreeClassifier(max_depth=3,random_state=seed)
 scoring=None if scorer==0 else ['neg_mean_squared_error','roc_auc','neg_mean_squared_error','f1_macro'][task] if scorer==1 else ['r2','neg_log_loss','r2','average_precision'][task]
 with config_context(enable_metadata_routing=bool(weighted)):
  if weighted:
   if prefix==0:preprocess.set_fit_request(sample_weight=False)
   tail.set_fit_request(sample_weight=True).set_score_request(sample_weight=True)
  base=Pipeline([('prefix',preprocess),('tail',tail)])
  if weighted:base.set_score_request(sample_weight=weighted==1)
  if (seed+prefix+scorer+backward)%2==0:
   base=Pipeline([('inner',base)])
   if weighted:base.set_score_request(sample_weight=weighted==1)
  if weighted and scoring is not None:scoring=get_scorer(scoring).set_score_request(sample_weight=weighted==1)
  if weighted==2 and scoring is None:scoring=unweighted_default
  model=SequentialFeatureSelector(base,n_features_to_select=2,direction='backward' if backward else 'forward',cv=KFold(3),scoring=scoring)
  data=x if storage==0 else csr_matrix(x) if storage==1 else csc_matrix(x)
  weights=1+.1*(np.arange(1,31)%7)
  model.fit(data,y,**({'sample_weight':weights} if weighted else {}))
  mapped=model.transform(x[:7]);inverse=model.inverse_transform(mapped)
 return np.concatenate([model.get_support().astype(int),model.get_support(indices=True),[model.n_features_in_,model.n_features_to_select_],mapped.ravel(order='F'),inverse.ravel(order='F')])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [SequentialFeatureSelector,Pipeline,IterativeImputer,StandardScaler,Ridge,LogisticRegression,DecisionTreeClassifier,KFold]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for index,cfg in enumerate(configurations(),1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');expected=reference(cfg)
  assert not any('Scoring failed' in str(w.message) for w in caught),('Source scorer failed',cfg)
  stem=out/f'case_{index:04}';input_path=Path(str(stem)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(stem)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60)
  Path(str(stem)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  try:actual=np.array([float(v) for v in proc.stdout.split()])
  except ValueError:actual=np.array([])
  case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught]);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   case['max_difference']=float(np.max(abs(actual-expected),initial=0))
   if not np.array_equal(actual[:8],expected[:8]) or not np.allclose(actual[8:],expected[8:],rtol=2e-9,atol=2e-10):report['failures'].append(dict(case=index,reason='selection or transform mismatch',difference=case['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(report['cases']),'composed-base SFS cases;',len(report['failures']),'failures',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
