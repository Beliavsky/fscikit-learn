"""Isomap actual neighbor backends, CSR fallback, projections and typed searches."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.preprocessing import KernelCenterer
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
 for dataset,family,storage,query,metric,mode,algorithm in itertools.product(range(3),range(2),range(2),range(2),[0,1,3,4],[0,2],range(4)):
  if metric<=2 and algorithm==2:continue
  if not storage and query and (algorithm in [2,3] or algorithm==0 and dataset!=1):continue
  yield dict(dataset=dataset,family=family,storage=storage,query=query,metric=metric,mode=mode,path=0,algorithm=algorithm)
 for dataset,family,metric,mode in itertools.product(range(2),[3,4],[1,3],[0,2]):
  yield dict(dataset=dataset,family=family,storage=0,query=0,metric=metric,mode=mode,path=0,algorithm=0)
 for metric,algorithm in itertools.product([1,3],[0,1]):
  yield dict(dataset=0,family=2,storage=0,query=0,metric=metric,mode=0,path=0,algorithm=algorithm)
 for algorithm in range(4):
  yield dict(dataset=0,family=0,storage=0,query=0,metric=5,mode=2,path=0,algorithm=algorithm)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._isomap','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in modules]};digest=sha(a.executable)
 t=np.arange(1,37);base=np.column_stack([.13*t,np.sin(.31*t),np.cos(.17*t)])
 rng=np.random.RandomState(742);datasets=[base,rng.normal(size=(18,17)),np.repeat(np.array([[0.,0.,0.],[1.,.2,0.],[3.,1.,.5],[5.,-.4,1.]]),3,axis=0)]
 expected=[];requests=[];inventory=list(cases());notes=0
 for number,c in enumerate(inventory):
  family,storage,query,metric,mode,path,algorithm=[c[k] for k in ['family','storage','query','metric','mode','path','algorithm']];x=datasets[c['dataset']].copy();q=x[:4].copy()+.001
  model=Isomap(n_neighbors=None if mode else 4,radius=1. if mode==1 else .1 if mode==2 else None,eigen_solver='dense',n_components=2,metric=[euclidean,weighted,chebyshev,'euclidean','manhattan','minkowski'][metric],p=3 if metric==5 else 2,neighbors_algorithm=['auto','brute','kd_tree','ball_tree'][algorithm],path_method=['FW','D'][path],n_jobs=1)
  if family in [1,4]:model=Pipeline([('map',model)])
  if family==2:model=Pipeline([('map',Pipeline([('map',model)]))])
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'map__';params={prefix+'neighbors_algorithm':(['brute','ball_tree'] if metric<=2 else ['brute','kd_tree','ball_tree']),prefix+'n_components':[1,2]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(x);model=search.best_estimator_
   else:model.fit(csr_matrix(x) if storage else x)
   z=model.transform(csr_matrix(q) if query else q)
  notes+=len(caught);m=last(model)
  with warnings.catch_warnings(record=True) as reconstruction_notes:
   warnings.simplefilter('always');reconstruction_error=float(m.reconstruction_error())
  notes+=len(reconstruction_notes)
  row=[[int(m.n_features_in_),int(m._n_features_out),len(x),{'brute':1,'kd_tree':2,'ball_tree':3}[m.nbrs_._fit_method]],m.dist_matrix_.ravel(order='F').tolist(),m.embedding_.ravel(order='F').tolist(),z.ravel(order='F').tolist(),[reconstruction_error],[float(np.sum(KernelCenterer().fit_transform(-.5*m.dist_matrix_**2)**2)),float(np.sum(m.kernel_pca_.eigenvalues_**2))],m.kernel_pca_.eigenvalues_.tolist()]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(x),x.shape[1],len(q),family,storage,query,metric,mode,path,algorithm]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in np.vstack([x,q]))+'\n')
  if (number+1)%100==0:print('Prepared Isomap backends',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0;unresolved=[];certificates=[]
 def zero_error_certificate(rows,want):
  n=int(want[0][2]);eps=np.finfo(float).eps;energy=[]
  for row in [rows,want]:
   D=np.asarray(row[1]).reshape(n,n,order='F');H=np.eye(n)-np.ones((n,n))/n;G=H@(-.5*D**2)@H
   E=np.asarray(row[5]);values=np.asarray(row[6]);recomputed=np.array([np.sum(G**2),np.sum(values**2)])
   gamma=128*eps*n*n
   if not np.all(abs(E-recomputed)<=gamma*np.maximum(1,abs(recomputed))):return None
   energy.append(E)
  bound=128*eps*n*n*max(1,float(np.sum(energy)))
  for row,E in zip([rows,want],energy):
   residual=float(E[0]-E[1]);error=float(row[4][0])
   if abs(residual)>bound:return None
   if np.isnan(error):
    if residual>bound:return None
   elif not np.isfinite(error) or error<0 or abs((n*error)**2-max(0,residual))>bound:return None
  return dict(native_residual=float(energy[0][0]-energy[0][1]),source_residual=float(energy[1][0]-energy[1][1]),cancellation_bound=bound,identity='independent centered-operator and eigenvalue energies')
 for c,want in zip(inventory,expected):
  rows=[];bad=[]
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1;rows.append(got)
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=2e-7,atol=2e-8,equal_nan=True) if field in [1,2,3,4,5,6] else np.array_equal(got,w))
   if not equal:
    item=dict(c,field=field,actual=got.tolist(),expected=w,max_error=float(np.max(abs(got-w))) if got.shape==(len(w),) else None)
    differences.append(item);bad.append(item)
  if bad:
   cert=zero_error_certificate(rows,want) if all(d['field']==4 for d in bad) else None
   if cert:
    altered=list(rows);altered[4]=np.array([1.])
    assert zero_error_certificate(altered,want) is None,'incorrect large error passed zero-residual certificate'
    certificates.append(dict(c,**cert,negative_control='incorrect reconstruction error 1.0 rejected'))
   else:unresolved.extend(bad)
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if unresolved else 'passed_with_recorded_roundoff' if differences else 'passed',configurations=len(inventory),groups=groups,differences=differences,unresolved_differences=unresolved,zero_error_certificates=certificates,inventory=inventory,source_warnings=notes,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not unresolved,[(d['dataset'],d['family'],d['storage'],d['query'],d['metric'],d['mode'],d['path'],d['field'],d['max_error']) for d in unresolved[:20]]
 print(len(inventory),'Isomap backend configurations;',groups,'groups;',len(differences),'raw zero-error differences;',len(unresolved),'unresolved groups',flush=True)
if __name__=='__main__':main()
