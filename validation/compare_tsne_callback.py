"""Callable exact/Barnes-Hut t-SNE against installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from sklearn.metrics import pairwise_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense(a):return a.toarray().ravel() if issparse(a) else a
def euclidean(a,b):return np.sqrt(np.sum((dense(a)-dense(b))**2))
def weighted(a,b):
 a,b=dense(a),dense(b);v=0.
 for j in range(len(a)):v+=(j%3+1)*abs(a[j]-b[j])
 return v
def squared(a,b):return np.sum((dense(a)-dense(b))**2)
def offset(a,b):return np.sum(abs(dense(a)-dense(b)))+.2
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -last(m).n_components
def cases():
 for dataset,family,storage,metric,method in itertools.product(range(3),range(3),range(2),range(5),range(2)):
  if storage and metric==4 and method==0:continue
  yield dict(dataset=dataset,family=family,storage=storage,metric=metric,method=method,control=0)
 for dataset,family,metric,method in itertools.product(range(3),[3,4],[0,4],range(2)):
  yield dict(dataset=dataset,family=family,storage=0,metric=metric,method=method,control=0)
 for dataset,storage,metric,method in itertools.product(range(3),range(2),[0,1],range(2)):
  yield dict(dataset=dataset,family=0,storage=storage,metric=metric,method=method,control=1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._t_sne','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in modules]};digest=sha(a.executable)
 t=np.arange(1,19);base=np.column_stack([np.sin(.31*t)+.1*t,np.cos(.17*t),np.sin(.53*t)])
 rng=np.random.RandomState(742);datasets=[base,rng.normal(size=(42,3)),rng.normal(size=(18,17))]
 expected=[];requests=[];inventory=list(cases());notes=0
 for number,c in enumerate(inventory):
  family,storage,metric,method=[c[k] for k in ['family','storage','metric','method']];x=datasets[c['dataset']]
  data=pairwise_distances(x,metric=weighted) if metric==4 else x.copy();distance=[euclidean,weighted,squared,offset,'precomputed'][metric]
  model=TSNE(n_components=2,random_state=42,perplexity=2.5,early_exaggeration=1.,learning_rate=.1,min_grad_norm=0. if c['control'] else 1.,max_iter=300,init='random',metric=distance,method=['exact','barnes_hut'][method],n_jobs=1)
  if family in [1,4]:model=Pipeline([('tsne',model)])
  if family==2:model=Pipeline([('tsne',Pipeline([('tsne',model)]))])
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'tsne__';params={prefix+'metric':(['precomputed',weighted] if metric==4 else [euclidean,weighted]),prefix+'n_components':[1,2]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(data.copy());model=search.best_estimator_
   else:model.fit_transform(csr_matrix(data) if storage else data.copy())
  notes+=len(caught);m=last(model)
  row=[[int(m.n_features_in_),int(m.n_iter_),int(m.n_components)],[float(m.kl_divergence_),float(m.learning_rate_)],m.embedding_.ravel(order='F').tolist()]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(data),data.shape[1],family,storage,metric,method,c['control']]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in data)+'\n')
  if (number+1)%40==0:print('Prepared callable t-SNE',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0
 for c,want in zip(inventory,expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-8,atol=3e-8) if field in [1,2] else np.array_equal(got,w))
   if not equal:differences.append(dict(c,field=field,actual=got.tolist(),expected=w,max_error=float(np.max(abs(got-w))) if got.shape==(len(w),) else None))
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),groups=groups,differences=differences,inventory=inventory,full_trajectory_cases=sum(c['control']==1 for c in inventory),source_warnings=notes,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d['dataset'],d['family'],d['storage'],d['metric'],d['method'],d['field'],d['max_error']) for d in differences[:20]]
 print(len(inventory),'callable t-SNE configurations;',groups,'groups PASS',flush=True)
if __name__=='__main__':main()
