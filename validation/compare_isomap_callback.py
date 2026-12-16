"""Isomap callable metrics, CSR queries, radius graphs and typed searches."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.manifold import Isomap
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense(a):return a.toarray().ravel() if issparse(a) else a
def euclidean(a,b):return np.sqrt(np.sum((dense(a)-dense(b))**2))
def weighted(a,b):
 a,b=dense(a),dense(b);v=0.
 for j in range(len(a)):v+=(j%3+1)*abs(a[j]-b[j])
 return v
def chebyshev(a,b):return np.max(abs(dense(a)-dense(b)))
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -last(m).n_components
def cases():
 for dataset,family,storage,query,metric,mode,path in itertools.product(range(2),range(3),range(2),range(2),range(3),range(3),range(2)):
  if dataset==0 and storage==0 and query==1:continue
  yield dict(dataset=dataset,family=family,storage=storage,query=query,metric=metric,mode=mode,path=path)
 for dataset,family,mode in itertools.product(range(2),[3,4],[0,2]):
  yield dict(dataset=dataset,family=family,storage=0,query=0,metric=0,mode=mode,path=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._isomap','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in modules]};digest=sha(a.executable)
 t=np.arange(1,19);base=np.column_stack([np.sin(.31*t)+.1*t,np.cos(.17*t),np.sin(.53*t)])
 rng=np.random.RandomState(742);datasets=[base,rng.normal(size=(23,17))]
 expected=[];requests=[];inventory=list(cases());notes=0
 for number,c in enumerate(inventory):
  family,storage,query,metric,mode,path=[c[k] for k in ['family','storage','query','metric','mode','path']];x=datasets[c['dataset']].copy();q=x[:4].copy()+.001
  model=Isomap(n_neighbors=None if mode else 4,radius=1. if mode==1 else .1 if mode==2 else None,eigen_solver='dense',n_components=2,metric=[euclidean,weighted,chebyshev][metric],path_method=['FW','D'][path],n_jobs=1)
  if family in [1,4]:model=Pipeline([('map',model)])
  if family==2:model=Pipeline([('map',Pipeline([('map',model)]))])
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'map__';params={prefix+'metric':[euclidean,weighted],prefix+'n_components':[1,2]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(x);model=search.best_estimator_
   else:model.fit(csr_matrix(x) if storage else x)
   z=model.transform(csr_matrix(q) if query else q)
  notes+=len(caught);m=last(model)
  row=[[int(m.n_features_in_),int(m._n_features_out),len(x)],m.dist_matrix_.ravel(order='F').tolist(),m.embedding_.ravel(order='F').tolist(),z.ravel(order='F').tolist(),[float(m.reconstruction_error())]]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(x),x.shape[1],len(q),family,storage,query,metric,mode,path]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in np.vstack([x,q]))+'\n')
  if (number+1)%100==0:print('Prepared callable Isomap',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0
 for c,want in zip(inventory,expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=2e-7,atol=2e-8) if field in [1,2,3,4] else np.array_equal(got,w))
   if not equal:differences.append(dict(c,field=field,actual=got.tolist(),expected=w,max_error=float(np.max(abs(got-w))) if got.shape==(len(w),) else None))
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),groups=groups,differences=differences,inventory=inventory,source_warnings=notes,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d['dataset'],d['family'],d['storage'],d['query'],d['metric'],d['mode'],d['path'],d['field'],d['max_error']) for d in differences[:20]]
 print(len(inventory),'callable Isomap configurations;',groups,'groups PASS',flush=True)
if __name__=='__main__':main()
