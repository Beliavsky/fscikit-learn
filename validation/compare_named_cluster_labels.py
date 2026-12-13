"""Typed named clustering scorers and model-selection parity with sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SequentialFeatureSelector,RFECV
from sklearn.model_selection import KFold,GridSearchCV
from sklearn.metrics import get_scorer
from sklearn import metrics,config_context
from scipy.sparse import csr_matrix,csc_matrix
NAMES=['adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score','homogeneity_score','mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def configurations():
 for metric,dtype,empty in itertools.product(range(9),range(8),range(2)):yield 0,dtype,metric,0,empty,7
 for metric,dtype,kind in itertools.product(range(9),range(8),[0,1,2,4]):yield 1,dtype,metric,kind,0,7
 for metric,kind,seed in itertools.product(range(9),range(5),[7,42]):
  yield 2,2 if (metric+kind)%2 else 1,metric,kind,0 if kind==3 else (metric+kind+seed)%3,seed
 for metric,kind,dtype in itertools.product([1,5,6],[0,2,3],[8,9]):yield 2,dtype,metric,kind,0,7
 for metric,storage in itertools.product(range(9),range(3)):yield 3,1,metric,2,storage,7
 for metric,kind,seed in itertools.product(range(9),range(4),[7,42]):yield 4,1,metric,kind,0,seed

def fixture(cfg):
 mode,dtype,metric,kind,storage,seed=cfg
 x=np.array([[np.sin(i*j*.71)+np.cos(i*(j+1)*.19) for j in range(1,6)] for i in range(1,37)])
 y=.125+.5*(x[:,1]>0)+1.*(x[:,3]>0)
 if dtype==2:y=1e100*(1+y)
 cluster=KMeans(n_clusters=4,n_init=1,max_iter=30,random_state=seed)
 reg=Ridge(alpha=.5,solver='lsqr',tol=1e-12)
 if kind==0:model=cluster
 elif kind==1:model=Pipeline([('prefix',StandardScaler(with_mean=False)),('tail',cluster)])
 elif kind==2:model=reg
 elif kind==3:
  for i in range(1,37):
   if i%4==0:x[i-1,0]=-99
   if i%5==0:x[i-1,2]=-99
  model=Pipeline([('prefix',IterativeImputer(missing_values=-99,max_iter=2,tol=0,sample_posterior=True,random_state=seed)),('tail',reg)])
 else:model=DummyRegressor()
 return x,y,model

def label_fixture(dtype,n):
 base=np.array([0,0,1,1,2,2,0,1,2,0,1,2])
 if dtype==0:labels=base
 elif dtype==1:labels=.125+.75*base
 elif dtype==2:labels=1e100*(1+base)
 elif dtype==3:labels=np.int64(2)**60+base.astype(np.int64)
 elif dtype==4:labels=base%2==0
 elif dtype==5:labels=np.array(['label-'+chr(97+i) for i in base])
 elif dtype==6:labels=np.array(['long-label-'*24+'label-'+chr(97+i) for i in base])
 else:labels=np.float32(.125)+np.float32(.25)*base.astype(np.float32)
 return labels[:n],np.array([0,1,1,1,2,2,0,2,2,1,0,2],dtype=float)[:n]

def reference(cfg):
 mode,dtype,metric,kind,storage,seed=cfg;name=NAMES[metric]
 if mode==0:
  y,p=label_fixture(dtype,0 if storage else 12)
  return np.array([getattr(metrics,name)(y,p)])
 x,y,model=fixture(cfg)
 if mode==1:
  model.fit(x,y);truth,_=label_fixture(dtype,12)
  return np.array([get_scorer(name)(model,x[:12],truth)])
 data=x if storage==0 else csr_matrix(x) if storage==1 else csc_matrix(x)
 if mode==2:
  if dtype==9:
   with config_context(enable_metadata_routing=True):
    if isinstance(model,Pipeline):model.steps[-1][1].set_fit_request(sample_weight=False)
    else:model.set_fit_request(sample_weight=False)
    scorer=get_scorer(name).set_score_request(sample_weight=True)
    fitted=SequentialFeatureSelector(model,n_features_to_select=2,cv=KFold(3),scoring=scorer).fit(data,y,sample_weight=1+.1*(np.arange(1,37)%7))
  else:
   fitted=SequentialFeatureSelector(model,n_features_to_select=2,cv=KFold(3),scoring=name).fit(data,y[:,None] if dtype==8 else y)
  return np.concatenate([fitted.get_support().astype(int),fitted.get_support(indices=True)])
 if mode==3:
  fitted=RFECV(Ridge(alpha=.5,solver='lsqr',tol=1e-12),cv=KFold(3),scoring=name).fit(data,y)
  cv=fitted.cv_results_;split=np.column_stack([cv[f'split{j}_test_score'] for j in range(3)])
  return np.concatenate([[fitted.n_features_],fitted.support_.astype(int),fitted.ranking_,cv['n_features'],split.ravel(order='F'),cv['mean_test_score'],cv['std_test_score']])
 if kind<=1:axis='n_clusters' if kind==0 else 'tail__n_clusters';values=[2,4]
 else:axis='alpha' if kind==2 else 'tail__alpha';values=[.25,1.]
 fitted=GridSearchCV(model,{axis:values},cv=KFold(3),scoring=name,return_train_score=True).fit(x,y)
 cv=fitted.cv_results_;parts=[np.column_stack([cv[f'split{j}_test_score'] for j in range(3)]).ravel(order='F'),cv['mean_test_score'],cv['std_test_score'],cv['rank_test_score'],np.column_stack([cv[f'split{j}_train_score'] for j in range(3)]).ravel(order='F'),[fitted.best_index_,fitted.best_score_],[fitted.score(x[:12],y[:12])]]
 return np.concatenate(parts)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(exist_ok=True,parents=True)
 sources={inspect.getsourcefile(c) for c in [KMeans,Ridge,DummyRegressor,Pipeline,SequentialFeatureSelector,RFECV,GridSearchCV,IterativeImputer]}
 sources.add(str(Path(sklearn.__file__).parent/'metrics/cluster/_supervised.py'))
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[],source_rejections=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 for code in [-1,-3,-4]:
  a,b=label_fixture(1,12)
  try:
   if code==-1:metrics.rand_score(a,b,sample_weight=np.ones(12))
   elif code==-3:a[0]=np.nan;metrics.adjusted_rand_score(a,b)
   else:metrics.adjusted_rand_score(a[:,None],b)
  except (ValueError,TypeError):report['source_rejections'].append(code)
  else:raise AssertionError(('Source accepted invalid scorer input',code))
 for index,cfg in enumerate(configurations(),1):
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:expected=reference(cfg);source_error=None
   except ValueError as error:
    assert cfg[0]==0 and cfg[2]==5 and cfg[4]==1,('Unexpected Source rejection',cfg,error)
    expected=np.array([]);source_error=str(error)
  assert (cfg[0]==2 and cfg[1] in [8,9]) or not any('Scoring failed' in str(w.message) for w in caught),('Unexpected Source scorer failure',cfg)
  stem=out/f'case_{index:04}';input_path=Path(str(stem)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n');np.savetxt(str(stem)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],text=True,capture_output=True,timeout=60)
  Path(str(stem)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  try:actual=np.array([float(v) for v in proc.stdout.split()])
  except ValueError:actual=np.array([])
  case=dict(case=index,configuration=cfg,warnings=[str(w.message) for w in caught],source_error=source_error);report['cases'].append(case)
  if source_error is not None:
   if proc.returncode==0 or 'fscikit-learn:' not in proc.stdout+proc.stderr or 'SIGFPE' in proc.stdout+proc.stderr or 'Fortran runtime error' in proc.stdout+proc.stderr:report['failures'].append(dict(case=index,reason='expected Source rejection did not match'))
  elif proc.returncode or actual.shape!=expected.shape:report['failures'].append(dict(case=index,reason='native failure or shape',returncode=proc.returncode,source_size=len(expected),actual_size=len(actual)))
  else:
   case['max_difference']=float(np.max(abs(actual-expected),initial=0))
   exact=7 if cfg[0]==2 else 16 if cfg[0]==3 else 0
   if not np.array_equal(actual[:exact],expected[:exact]) or not np.allclose(actual[exact:],expected[exact:],rtol=2e-9,atol=2e-10):report['failures'].append(dict(case=index,reason='selection or numerical mismatch',difference=case['max_difference']))
  if index%20==0:save()
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save();print(report['status'],len(report['cases']),'named cluster-label cases;',len(report['failures']),'failures',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
