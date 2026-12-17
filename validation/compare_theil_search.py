"""Actual sklearn 1.6.1 grid-search oracle for TheilSen constructor adapters."""
from pathlib import Path
import hashlib, itertools, json, math, os, subprocess, sys, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy, sklearn
from sklearn.base import clone
from sklearn.linear_model import TheilSenRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import sklearn.linear_model._theil_sen as source
import build_theil_search as cfg

ROOT=cfg.ROOT; OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES=['fit_intercept','n_subsamples','max_subpopulation','max_iter','tol','random_state']

def compare():
 assert sys.version_info[:3]==(3,13,3)
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed'
 assert all(sha(p)==digest for p,digest in package['inputs'].items())
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==meta['sha256'] for p,meta in package['binaries'].items())
 report=dict(status='running',versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
             source={str(Path(source.__file__)):sha(source.__file__)},cases=[],guards=[],fields=0,max_abs_error=0.,rtol=2e-7,atol=2e-7)
 def save(): (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 def check(actual,expected,name,exact=False):
  a=np.asarray(actual).reshape(-1);e=np.asarray(expected).reshape(-1)
  assert a.shape==e.shape,(name,a.shape,e.shape)
  assert np.all(np.isfinite(a)) and np.all(np.isfinite(e)),name
  if exact: np.testing.assert_array_equal(a,e,err_msg=name)
  else:
   np.testing.assert_allclose(a,e,rtol=report['rtol'],atol=report['atol'],err_msg=name)
   report['max_abs_error']=max(report['max_abs_error'],float(np.max(np.abs(a-e),initial=0)))
  report['fields']+=a.size
 save()
 for case,(dataset,kind,seed,intercept,scoring,axis) in enumerate(itertools.product(range(3),range(3),(7,2026),(0,1),(0,1),range(6))):
  n,p=[(24,1),(30,3),(36,2)][dataset]
  rng=np.random.RandomState(918+dataset)
  x=np.asarray(rng.normal(size=(n,p)),order='C');x*=np.arange(1,p+1)*1.7
  y=.7+x@np.linspace(.4,1.3,p)+rng.normal(scale=.16,size=n)
  y[::7]+=np.linspace(-4,6,len(y[::7]))
  q=rng.normal(size=(7,p))
  sub=0 if seed==7 else p+2
  options=dict(fit_intercept=bool(intercept),n_subsamples=None if sub==0 else sub,max_subpopulation=11,
               max_iter=120,tol=1e-6,random_state=seed,n_jobs=1)
  leaf=TheilSenRegressor(**options)
  prefix=''
  estimator=leaf
  if kind:
   estimator=Pipeline([('scale',StandardScaler()),('model',leaf)]);prefix='model__'
   if kind==2:
    estimator=Pipeline([('scale',StandardScaler()),('inner',estimator)]);prefix='inner__model__'
  prefit=(dataset+kind+int(seed==2026)+intercept+scoring+axis)%2
  values=[[False,True],[None,p+2],[7,19],[1,300],[1e-2,1e-7],[0,42]][axis]
  name=prefix+NAMES[axis]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if prefit: estimator.fit(x,y)
   fresh=clone(estimator)
   actual_leaf=fresh
   while isinstance(actual_leaf,Pipeline): actual_leaf=actual_leaf.steps[-1][1]
   assert not hasattr(actual_leaf,'coef_')
   reference=GridSearchCV(estimator,{name:values},cv=3,return_train_score=True,
                         scoring=None if scoring==0 else 'neg_mean_squared_error',error_score='raise').fit(x,y)
  data=OUT/'search.in';output=OUT/'search.out'
  with data.open('w') as stream:
   stream.write(f'{n} {p} {kind} {axis+1} {prefit} {seed} {intercept} {sub} 11 120 1e-6 {scoring}\n')
   np.savetxt(stream,np.column_stack([x,y]),fmt='%.17g');np.savetxt(stream,q,fmt='%.17g')
  with (OUT/'driver.log').open('w') as log:
   run=subprocess.run([binaries['reference_theil_search'],data,output],stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(case,(OUT/'driver.log').read_text())
  lines=[np.fromstring(line,sep=' ') for line in output.read_text().splitlines()]
  assert len(lines)==13,(case,len(lines))
  result=reference.cv_results_
  best=reference.best_estimator_
  while isinstance(best,Pipeline): best=best.steps[-1][1]
  fields=[([reference.best_index_+1,reference.n_splits_],True),([reference.best_score_],False),
          (np.column_stack([result[f'split{fold}_test_score'] for fold in range(3)]).ravel(order='F'),False),
          (result['mean_test_score'],False),(result['std_test_score'],False),(result['rank_test_score'],True),
          (np.column_stack([result[f'split{fold}_train_score'] for fold in range(3)]).ravel(order='F'),False),
          (reference.predict(q),False),([reference.score(x,y)],False),
          ([p,min(p+int(best.fit_intercept),n) if best.n_subsamples is None else best.n_subsamples,
            best.n_subpopulation_,best.n_iter_,int(best.n_subpopulation_==math.comb(n,min(p+int(best.fit_intercept),n) if best.n_subsamples is None else best.n_subsamples))],True),
          (np.r_[best.coef_,best.intercept_,best.breakdown_],False),
          ([best.max_iter,best.max_subpopulation,0 if best.n_subsamples is None else best.n_subsamples,best.random_state,int(best.fit_intercept)],True),
          ([best.tol],False)]
  try:
   for field,(expected,exact) in enumerate(fields):check(lines[field],expected,f'case {case} field {field}',exact)
  except Exception:
   report.update(status='failed',failed_case=case,configuration=[dataset,kind,seed,intercept,scoring,axis]);save();raise
  report['cases'].append(dict(dataset=dataset,kind=kind,seed=seed,intercept=intercept,scoring=scoring,axis=NAMES[axis],prefit=prefit))
  if (case+1)%72==0:save();print(f'{case+1} sklearn TheilSen searches PASS',flush=True)
 # Runtime rejections must agree with the actual Source API, not a hand-written predicate.
 actions={
  'unfitted':lambda:clone(TheilSenRegressor().fit(x,y)).predict(q),
  'zero':lambda:TheilSenRegressor(n_subsamples=0).fit(x,y),
  'float_subsamples':lambda:TheilSenRegressor(n_subsamples=4.).fit(x,y),
  'unknown':lambda:TheilSenRegressor().set_params(positive=True),
  'weighted':lambda:TheilSenRegressor().fit(x,y,sample_weight=np.ones(n)),
  'negative_seed':lambda:TheilSenRegressor(random_state=-1).fit(x,y)}
 for mode,action in actions.items():
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');action()
  except (ValueError,TypeError) as error: source_error=type(error).__name__+': '+str(error)
  else:raise AssertionError(('Source accepted',mode))
  run=subprocess.run([binaries['test_theil_search'],mode],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  (OUT/(mode+'.log')).write_text(run.stdout)
  assert run.returncode!=0 and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout,(mode,run.stdout)
  report['guards'].append(dict(mode=mode,source_error=source_error,returncode=run.returncode))
 assert all(sha(p)==digest for p,digest in package['inputs'].items())
 report.update(status='passed',searches=len(report['cases']),cv_fits=6*len(report['cases']),refits=len(report['cases']))
 save();print('TheilSen search oracle PASS',flush=True)
 return report

if __name__=='__main__':compare()
