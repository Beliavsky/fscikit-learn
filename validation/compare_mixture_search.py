"""Mixture target-free model search against pinned sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.stats import rankdata
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV
from sklearn.mixture import GaussianMixture,BayesianGaussianMixture

COVS=['full','tied','diag','spherical']
INITS=['kmeans','random','random_from_data','k-means++']
FIELDS=['split_test','split_train','mean','std','ranks','labels','probability','samples']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for kind,family,cov,init,target,trained in itertools.product(range(2),range(4),range(4),range(4),range(3),range(2)):
  yield dict(kind=kind,family=family,cov=cov,init=init,target=target,trained=trained,seed=7*((family+cov+init+target)%2))

def arrays(c):
 rng=np.random.RandomState(801+c['seed']);x=rng.normal(size=(48,3));q=rng.normal(size=(5,3))
 x[24:]+=3;q[3:]+=3
 return x,q

def request(c):
 return ' '.join(str(c[k]) if k not in ('cov','init') else str(c[k]+1) for k in ['kind','family','cov','init','target','trained','seed'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))

def source(c):
 x,q=arrays(c);options=dict(n_components=2,max_iter=4,random_state=c['seed'],reg_covar=1.e-4,covariance_type=COVS[c['cov']],init_params=INITS[c['init']],warm_start=True)
 if c['kind']==0:model=GaussianMixture(**options)
 else:
  cov=.5*np.eye(3) if c['cov']<2 else np.full(3,.5) if c['cov']==2 else .5
  model=BayesianGaussianMixture(**options,mean_prior=np.array([.1,.2,.3]),covariance_prior=cov,mean_precision_prior=2.,weight_concentration_prior=.7,degrees_of_freedom_prior=5.)
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  if c['trained']:model.fit(x)
  old_means=model.means_.copy() if c['trained'] else None
  grid=dict(n_components=[1,2],reg_covar=[1.e-4,.05]);common=dict(cv=3,return_train_score=True,error_score='raise')
  if c['family']==0:search=GridSearchCV(model,grid,**common)
  elif c['family']==1:search=RandomizedSearchCV(model,grid,n_iter=3,random_state=c['seed'],**common)
  elif c['family']==2:search=HalvingGridSearchCV(model,grid,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**common)
  else:search=HalvingRandomSearchCV(model,grid,n_candidates=4,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**common)
  y=None if c['target']==0 else np.ones(48,dtype=float if c['target']==1 else int)
  search.fit(x,y)
  score=search.score(q,None if c['target']==0 else np.zeros(1))
  if old_means is not None:np.testing.assert_array_equal(model.means_,old_means)
 r=search.cv_results_;best=search.best_estimator_;flat=lambda a:np.asarray(a).ravel(order='F').tolist()
 return dict(metadata=[len(r['params']),int(search.best_index_)+1,float(search.best_score_),float(score),best.n_components,best.reg_covar],
  split_test=flat(np.column_stack([r[f'split{i}_test_score']for i in range(3)])),split_train=flat(np.column_stack([r[f'split{i}_train_score']for i in range(3)])),
  mean=flat(r['mean_test_score']),std=flat(r['std_test_score']),ranks=flat(r['rank_test_score']),labels=flat(search.predict(q)),probability=flat(search.predict_proba(q)),samples=flat(search.score_samples(q)),
  iterations=int(search.n_iterations_)if c['family']>=2 else 0,resources=search.n_resources_ if c['family']>=2 else [],candidates=search.n_candidates_ if c['family']>=2 else [],warnings=len(notes))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());requests=[request(c)for c in cases];expected=[source(c)for c in cases];records=[];output_hash=hashlib.sha256()
 for start in range(0,len(cases),16):
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   proc=subprocess.run([args.executable],input=''.join(requests[start:start+16]),text=True,stdout=output,stderr=subprocess.PIPE)
   output.seek(0);text=output.read()
  assert proc.returncode==0,(start,proc.stderr,text[-1000:]);output_hash.update(text.encode());rows=iter(text.splitlines())
  for index in range(start,min(start+16,len(cases))):
   want=expected[index];actual=dict(metadata=np.fromstring(next(rows),sep=' ').tolist())
   for field in FIELDS:actual[field]=np.fromstring(next(rows),sep=' ').tolist()
   actual['iterations']=int(next(rows));actual['resources']=list(map(int,next(rows).split()));actual['candidates']=list(map(int,next(rows).split()))
   diff=[]
   for field in ['split_test','split_train','mean','std','probability','samples']:
    if len(actual[field])!=len(want[field])or not np.allclose(actual[field],want[field],atol=3e-7,rtol=3e-7):diff.append(field)
   for field in ['ranks','labels','iterations','resources','candidates']:
    if actual[field]!=want[field]:diff.append(field)
   a,b=actual['metadata'],want['metadata']
   if any(a[i]!=b[i]for i in [0,1,4]):diff.append('selection')
   if not np.allclose([a[i]for i in [2,3,5]],[b[i]for i in [2,3,5]],atol=3e-7,rtol=3e-7):diff.append('score')
   assert rankdata(-np.asarray(actual['mean']),method='min').tolist()==actual['ranks']
   begin=0 if not actual['candidates']else int(a[0])-actual['candidates'][-1]
   assert int(a[1])==begin+int(np.argmax(actual['mean'][begin:]))+1
   records.append(dict(case=cases[index],native=actual,source=want,differences=diff,native_ranking_replay=True))
  assert next(rows,None)is None
 failures=[i for i,r in enumerate(records)if r['differences']]
 result=dict(cases=len(records),failures=failures,records=records,sklearn=sklearn.__version__,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('Mixture search:',len(records),'cases;',len(failures),'strict failures');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
