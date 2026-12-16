"""LLE neighbor backends, Source indices, query geometry and live parameters."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.manifold._locally_linear import barycenter_weights
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -1.
def cases():
 for dataset,family,algorithm,method in itertools.product(range(2),range(3),range(4),range(4)):
  yield dict(dataset=dataset,family=family,algorithm=algorithm,method=method,control=0)
 for family,algorithm in itertools.product(range(3),range(4)):
  yield dict(dataset=2,family=family,algorithm=algorithm,method=0,control=0)
 for dataset,algorithm,control in itertools.product(range(2),range(4),[1,2,3]):
  yield dict(dataset=dataset,family=0,algorithm=algorithm,method=0,control=control)
 for dataset,family,method in itertools.product(range(2),[3,4],[0,2]):
  yield dict(dataset=dataset,family=family,algorithm=0,method=method,control=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 names=['sklearn.manifold._locally_linear','sklearn.neighbors._base','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in names]};digest=sha(a.executable)
 rng=np.random.RandomState(722);u=rng.uniform(-1,1,size=(36,2));sheet=np.column_stack([u,.2*np.sin(2*u[:,0])+u[:,1]**2])+rng.normal(scale=.01,size=(36,3))
 datasets=[sheet,rng.normal(size=(24,17)),np.repeat(rng.normal(size=(6,3)),3,axis=0)]
 inventory=list(cases());expected=[];requests=[];notes=0
 for number,c in enumerate(inventory):
  dataset,family,algorithm,method,control=[c[k] for k in ['dataset','family','algorithm','method','control']];x=datasets[dataset];q=x[:5]+.003
  model=LocallyLinearEmbedding(n_neighbors=8,n_components=1 if control==3 else 2,eigen_solver='dense',random_state=42,method=['standard','hessian','modified','ltsa'][method],neighbors_algorithm=['auto','brute','kd_tree','ball_tree'][algorithm])
  if family in [1,4]:model=Pipeline([('map',model)])
  if family==2:model=Pipeline([('map',Pipeline([('map',model)]))])
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'map__';params={prefix+'neighbors_algorithm':['brute','kd_tree','ball_tree'],prefix+'n_neighbors':[7,8]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(x);model=search.best_estimator_
   else:model.fit(x)
   fitted=last(model);fit_k=fitted.n_neighbors
   indices=fitted.nbrs_.kneighbors(fitted.nbrs_._fit_X,n_neighbors=fit_k+1,return_distance=False)[:,1:]
   weights=barycenter_weights(x,fitted.nbrs_._fit_X,indices,reg=fitted.reg) if method==0 else np.zeros(indices.shape)
   if control==1:fitted.n_neighbors=4
   if control==2:fitted.neighbors_algorithm='bad'
   if control==3:fitted.n_components=3
   z=model.transform(q)
  notes+=len(caught)
  row=[[int(fitted.n_features_in_),fitted.embedding_.shape[1],{'brute':1,'kd_tree':2,'ball_tree':3}[fitted.nbrs_._fit_method],z.shape[1]],(indices+1).ravel(order='F').tolist(),weights.ravel(order='F').tolist(),fitted.embedding_.ravel(order='F').tolist(),z.ravel(order='F').tolist(),[float(fitted.reconstruction_error_)]]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(x),x.shape[1],len(q),family,algorithm,method,control]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in np.vstack([x,q]))+'\n')
  if (number+1)%40==0:print('Prepared LLE backends',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0;raw=[]
 for c,want in zip(inventory,expected):
  actual=[np.fromstring(next(lines),sep=' ') for _ in want];groups+=len(want)
  for field in [0,1,2,5,6,7,8]:
   got=actual[field];w=want[field]
   same=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-7,atol=3e-8) if field in [2,5] else np.array_equal(got,w))
   if not same:differences.append(dict(c,field=field,actual=got.tolist(),expected=w))
  n=len(datasets[c['dataset']]);d=want[0][1];out=want[0][3]
  A=actual[3].reshape(n,d,order='F');B=np.asarray(want[3]).reshape(n,d,order='F');Q=actual[4].reshape(5,out,order='F');R=np.asarray(want[4]).reshape(5,out,order='F');width=min(d,out)
  for label,got,w in [('training_gram',A@A.T,B@B.T),('query_gram',Q@Q.T,R@R.T),('cross_gram',A[:,:width]@Q[:,:width].T,B[:,:width]@R[:,:width].T)]:
   if not np.allclose(got,w,rtol=3e-7,atol=3e-8):differences.append(dict(c,field=label,max_error=float(np.max(abs(got-w)))))
  if not np.allclose(A,B,rtol=3e-7,atol=3e-8) or not np.allclose(Q,R,rtol=3e-7,atol=3e-8):raw.append(dict(c,embedding_error=float(np.max(abs(A-B))),query_error=float(np.max(abs(Q-R)))))
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),groups=groups,differences=differences,raw_coordinate_differences=raw,inventory=inventory,source_warnings=notes,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d['dataset'],d['method'],d['algorithm'],d['family'],d['control'],d['field']) for d in differences[:25]]
 print(len(inventory),'LLE backend configurations;',groups,'groups;',len(raw),'raw coordinate differing cases',flush=True)
if __name__=='__main__':main()
