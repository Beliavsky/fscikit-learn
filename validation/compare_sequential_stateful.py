"""Target-free and recursive SFS Pipeline bases versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn import config_context
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KernelDensity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.frozen import FrozenEstimator
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import KFold
from sklearn.metrics import get_scorer
from scipy.sparse import csr_matrix,csc_matrix
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def unweighted_default(model,x,y=None):
 with config_context(enable_metadata_routing=False):return model.score(x,y)

def configurations():
 for kind,seed,prefix,backward in itertools.product(range(3),[0,42],range(3),range(2)):
  for storage in (range(3) if kind==1 and prefix==0 else [0]):
   yield kind,seed,prefix,backward,storage,0,0,0
  if prefix==2:
   yield kind,seed,prefix,backward,0,0,1,0
   for scorer in [1,2]:yield kind,seed,prefix,backward,0,scorer,scorer,0
 for kind,seed,backward in itertools.product(range(3),[0,42],range(2)):
  yield kind,seed,2,backward,0,1,0,0
 for seed,kind,storage in itertools.product([0,42],[3,4],range(3)):
  if kind==4 and storage:continue
  yield kind,seed,0,1,storage,0,int(kind==3),0
 for seed,prefix,weighted in itertools.product([0,42],[0,2],[1,2]):
  yield 1,seed,prefix,0,0,0,0,weighted
 for seed,prefix in itertools.product([0,42],[0,2]):
  yield 0,seed,prefix,0,0,0,0,2

def reference(cfg):
 kind,seed,prefix,backward,storage,scorer,target,weighted=cfg
 x=np.array([[np.sin(i*j*.71)+np.cos(i*(j+1)*.19) for j in range(1,5)] for i in range(1,25)])
 y=3*x[:,1]-x[:,3]
 if target==2:y=(y>0).astype(float)
 if prefix and kind<3:
  for i in range(1,25):
   if i%4==0:x[i-1,0]=-99
   if i%5==0:x[i-1,2]=-99
 tail=KernelDensity(bandwidth=.7) if kind in [0,4] else KMeans(n_clusters=2,n_init=1,max_iter=30,random_state=seed) if kind==1 else PCA(svd_solver='full') if kind==2 else Ridge(alpha=.5,solver='lsqr',tol=1e-12)
 if kind>=3:
  inner=Ridge(alpha=.5,solver='lsqr',tol=1e-12) if kind==3 else KernelDensity(bandwidth=.7)
  preprocess=SequentialFeatureSelector(inner,n_features_to_select=1,cv=KFold(2))
 else:preprocess=StandardScaler(with_mean=False) if prefix==0 else IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=prefix==2,random_state=seed)
 scoring=None if scorer==0 else 'neg_mean_squared_error' if scorer==1 else 'adjusted_rand_score'
 with config_context(enable_metadata_routing=bool(weighted)):
  if weighted:
   if prefix==0:preprocess.set_fit_request(sample_weight=False)
   tail.set_fit_request(sample_weight=True)
   if kind==1:tail.set_score_request(sample_weight=True)
  base=Pipeline([('prefix',preprocess),('tail',tail)]);core=base
  if weighted and kind==1:base.set_score_request(sample_weight=weighted==1)
  if (seed+prefix+target)%2==0:
   base=Pipeline([('inner',base)])
   if weighted and kind==1:base.set_score_request(sample_weight=weighted==1)
  if weighted==2:scoring=unweighted_default
  selector=SequentialFeatureSelector(base,n_features_to_select=2,direction='backward' if backward else 'forward',cv=KFold(2),scoring=scoring)
  data=x if storage==0 else csr_matrix(x) if storage==1 else csc_matrix(x)
  weights=1+.1*(np.arange(1,25)%7)
  selector.fit(data,None if target==0 else y,**({'sample_weight':weights} if weighted else {}))
  mapped=selector.transform(x[:7]);inverse=selector.inverse_transform(mapped)
  core.fit(x,y if kind==3 else None,**({'sample_weight':weights} if weighted else {}))
  with config_context(enable_metadata_routing=False):
   value=core.score(x[:7],y[:7] if kind==3 else None,**({'sample_weight':weights[:7]} if weighted==1 else {}))
  parts=[selector.get_support().astype(int),selector.get_support(indices=True),[selector.n_features_in_,selector.n_features_to_select_],mapped.ravel(order='F'),inverse.ravel(order='F'),[value]]
  if kind in [0,2,4]:parts.append(core.score_samples(x[:7]))
  if kind==0:
   frozen=FrozenEstimator(KernelDensity(bandwidth=.7).fit(x));frozen.fit(x,None,sample_weight=weights)
   parts.append(frozen.score_samples(x[:7]))
 return np.concatenate(parts)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [SequentialFeatureSelector,Pipeline,IterativeImputer,StandardScaler,KernelDensity,KMeans,PCA,Ridge,KFold,FrozenEstimator]}
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for index,cfg in enumerate(configurations(),1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');expected=reference(cfg)
  allowed_scoring_failure=cfg[5]>0 and (cfg[0] in [0,2] or cfg[6]==0)
  assert allowed_scoring_failure or not any('Scoring failed' in str(w.message) for w in caught),('Unexpected Source scorer failure',cfg)
  stem=out/f'case_{index:04}';input_path=Path(str(stem)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(stem)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60)
  Path(str(stem)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  try:actual=np.array([float(v) for v in proc.stdout.split()])
  except ValueError:actual=np.array([])
  case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught],expected_scoring_failure=allowed_scoring_failure);report['cases'].append(case)
  if proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   case['max_difference']=float(np.max(abs(actual-expected),initial=0))
   if not np.array_equal(actual[:8],expected[:8]) or not np.allclose(actual[8:],expected[8:],rtol=2e-9,atol=2e-10):report['failures'].append(dict(case=index,reason='selection or transform mismatch',difference=case['max_difference']))
  if index%10==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(report['cases']),'stateful SFS cases;',len(report['failures']),'failures',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
