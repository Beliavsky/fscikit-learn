"""Compare composed AP outputs and custom-scored searches with installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,importlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import AffinityPropagation
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -len(last(m).cluster_centers_indices_)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._affinity_propagation','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']]}
 digest=sha(a.executable);requests=[];expected=[];cases=[]
 rng=np.random.RandomState(19)
 x=rng.normal(scale=.08,size=(18,3))+np.repeat([-2.,0.,3.],6)[:,None]
 for family,storage,aff,pref,control in itertools.product(range(5),range(2),range(2),range(4),range(2)):
  if (storage and aff) or (family>=3 and storage):continue
  data=-np.sum((x[:,None,:]-x[None,:,:])**2,axis=2) if aff else x.copy()
  prefs=[None,-3.,np.array([-2.,-4.]),np.array([[-2.,-3.],[-4.,-5.]])]
  model=AffinityPropagation(random_state=42,damping=.7,max_iter=1 if control else 60,convergence_iter=15 if control else 5,affinity='precomputed' if aff else 'euclidean',preference=prefs[pref])
  if family in [1,4]:model=Pipeline([('ap',model)])
  if family==2:model=Pipeline([('ap',Pipeline([('ap',model)]))])
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if family>=3:
    prefix='' if family==3 else 'ap__'
    params={prefix+'damping':[.6,.8],prefix+'preference':[None,-3.]}
    search=(GridSearchCV(model,params,cv=3,scoring=score) if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score))
    search.fit(data);model=search.best_estimator_
   else:model.fit_predict(csr_matrix(data) if storage else data)
   prediction=[] if aff else model.predict(csr_matrix(data) if storage else data).tolist()
  fitted=last(model)
  row=[(np.asarray(fitted.cluster_centers_indices_)+1).tolist(),fitted.labels_.tolist(),prediction,[int(fitted.n_features_in_),int(fitted.n_iter_),len(fitted.cluster_centers_indices_)],fitted.affinity_matrix_.ravel(order='F').tolist()]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]])
  cases.append(dict(family=family,storage=storage,affinity=aff,preference=pref,control=control));expected.append(row)
  requests.append(' '.join(map(str,[len(data),data.shape[1],family,storage,aff,pref,control]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in data)+'\n')
 run=subprocess.run([a.executable],input=''.join(requests),text=True,capture_output=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0
 for case,want in zip(cases,expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=5e-13,atol=5e-13) if field in [4,5,7] else np.array_equal(got,w))
   if not equal:differences.append(dict(case,field=field,actual=got.tolist(),expected=w))
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='passed' if not differences else 'failed',configurations=len(cases),groups=groups,differences=differences,sklearn=sklearn.__version__,sources=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not differences,differences[:4]
 print(len(cases),'composed AP cases;',groups,'groups PASS',flush=True)
if __name__=='__main__':main()
