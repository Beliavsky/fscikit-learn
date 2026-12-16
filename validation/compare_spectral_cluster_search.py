"""Source comparisons for SpectralClustering affinities, composition and searches."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from scipy.sparse.csgraph import laplacian,connected_components
from sklearn.cluster import SpectralClustering
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense(a):return a.toarray().ravel() if issparse(a) else a
def kernel(a,b):return np.exp(-.4*np.sum((dense(a)-dense(b))**2))
def asymmetric(a,b):return kernel(a,b)+.01*dense(a)[0]
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):
 m=last(m);return -m.n_features_in_-.01*(m.n_components or m.n_clusters)-(.25 if callable(m.affinity) else 0)
def cases():
 for family,storage,aff,solver,assignment in itertools.product(range(3),range(2),range(6),range(2),range(3)):
  yield dict(family=family,storage=storage,affinity=aff,solver=solver,assignment=assignment,components=0)
 for family,storage,aff,solver in itertools.product(range(3),range(2),[1,2],range(2)):
  yield dict(family=family,storage=storage,affinity=aff,solver=solver,assignment=0,components=2)
 for family,aff,solver,assignment in itertools.product([3,4],[1,3,5],range(2),range(3)):
  yield dict(family=family,storage=0,affinity=aff,solver=solver,assignment=assignment,components=0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.cluster._spectral','sklearn.manifold._spectral_embedding','sklearn.metrics.pairwise','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in modules]};digest=sha(a.executable)
 capture_module=importlib.import_module('sklearn.cluster._spectral');original=capture_module._spectral_embedding
 rng=np.random.RandomState(714);g=np.arange(36)%3
 x=rng.normal(scale=.17,size=(36,3))+np.column_stack([g*1.5,g*.9,g*.3])
 similarity=np.exp(-.4*np.sum((x[:,None,:]-x[None,:,:])**2,axis=2));distances=np.sqrt(np.sum((x[:,None,:]-x[None,:,:])**2,axis=2))
 requests=[];expected=[];inventory=list(cases());notes=0
 from unittest.mock import patch
 for number,c in enumerate(inventory):
  family,storage,aff,solver,assignment,components=[c[k] for k in ['family','storage','affinity','solver','assignment','components']]
  data=similarity.copy() if aff==3 else distances.copy() if aff==5 else x.copy()
  affinity=['rbf',kernel,asymmetric,'precomputed','nearest_neighbors','precomputed_nearest_neighbors'][aff]
  model=SpectralClustering(n_clusters=3,n_init=3,n_neighbors=5,random_state=42,gamma=.4,n_components=components or None,eigen_tol=1.e-10,eigen_solver=['arpack','lobpcg'][solver],assign_labels=['cluster_qr','kmeans','discretize'][assignment],affinity=affinity)
  if family in [1,4]:model=Pipeline([('spectral',model)])
  if family==2:model=Pipeline([('spectral',Pipeline([('spectral',model)]))])
  captured={}
  def capture(*args,**kwargs):
   z=original(*args,**kwargs);captured['embedding']=z.copy();return z
  with warnings.catch_warnings(record=True) as caught,patch.object(capture_module,'_spectral_embedding',capture):
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'spectral__'
    params={prefix+'affinity':([affinity,kernel] if aff in [3,5] else [kernel,'rbf']),prefix+'n_components':[None,2]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(data);model=search.best_estimator_
   else:model.fit_predict(csr_matrix(data) if storage else data)
  notes+=len(caught);fitted=last(model);s=fitted.affinity_matrix_;s=s.toarray() if issparse(s) else s
  z=captured['embedding'];row=[fitted.labels_.tolist(),[int(fitted.n_features_in_),3,components if family<3 else (fitted.n_components or 0)],s.ravel(order='F').tolist(),(z@z.T).ravel(order='F').tolist()]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(data),data.shape[1],family,storage,aff,solver,assignment,components]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in r) for r in data)+'\n')
  if (number+1)%50==0:print('Prepared spectral workflows',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0;diagnostics=[];unresolved=[]
 for c,want in zip(inventory,expected):
  rows=[];case_differences=[]
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1;rows.append(got)
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-7,atol=3e-9) if field==3 else np.allclose(got,w,rtol=5e-13,atol=5e-13) if field in [2,4,6] else np.array_equal(got,w))
   if not equal:
    item=dict(c,field=field,max_error=float(np.max(abs(got-w))) if got.shape==(len(w),) else None,actual=got.tolist(),expected=w)
    differences.append(item);case_differences.append(item)
  if case_differences:
   labels=rows[0];source_labels=np.asarray(want[0]);same_partition=np.array_equal(labels[:,None]==labels,source_labels[:,None]==source_labels)
   affinity=np.asarray(want[2]).reshape(len(x),len(x),order='F')
   disconnected=connected_components(csr_matrix(affinity),directed=False)[0]>1
   admissible=c['affinity'] in [4,5] and disconnected and same_partition and all(d['field'] in [0,3] for d in case_differences)
   certificates=[]
   if any(d['field']==3 for d in case_differences):
    L,dd=laplacian(affinity,normed=True,return_diag=True)
    for gram in [rows[3],np.asarray(want[3])]:
     G=gram.reshape(len(x),len(x),order='F');P=dd[:,None]*G*dd[None,:]
     values,vectors=np.linalg.eigh(P);k=int(round(np.trace(P)));U=vectors[:,-k:]
     cert=dict(rank=k,idempotence=float(np.linalg.norm(P@P-P)),invariant_residual=float(np.linalg.norm(L@P-P@L@P)),ritz=np.linalg.eigvalsh(U.T@L@U).tolist())
     certificates.append(cert)
    admissible=admissible and all(q['idempotence']<3e-7 and q['invariant_residual']<3e-7 for q in certificates) and certificates[0]['rank']==certificates[1]['rank'] and np.allclose(certificates[0]['ritz'],certificates[1]['ritz'],rtol=3e-7,atol=3e-9)
   if admissible:diagnostics.append(dict(c,kind='disconnected_graph_invariant_subspace_or_label_permutation',fields=[d['field'] for d in case_differences],partition_matches=True,certificates=certificates))
   else:unresolved.extend(case_differences)
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if unresolved else 'passed_with_recorded_differences' if differences else 'passed',configurations=len(inventory),groups=groups,source_warnings=notes,differences=differences,unresolved_differences=unresolved,numerical_diagnostics=diagnostics,inventory=inventory,sklearn=sklearn.__version__,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not unresolved,[(d['family'],d['affinity'],d['solver'],d['assignment'],d['components'],d['field'],d['max_error']) for d in unresolved[:20]]
 print(len(inventory),'spectral workflow cases;',groups,'groups;',len(differences),'strict Source differences;',len(unresolved),'unresolved groups',flush=True)
if __name__=='__main__':main()
