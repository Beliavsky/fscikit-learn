"""Whole-input SpectralEmbedding callback graphs versus installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.manifold import SpectralEmbedding
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from sklearn.metrics.pairwise import rbf_kernel
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense_graph(x):return rbf_kernel(x,gamma=.4)
def sparse_graph(x):return csr_matrix(dense_graph(x))
def asymmetric_graph(x):
 a=dense_graph(x);v=x.toarray() if issparse(x) else x;return a+.01*v[:,0,None]
def chain_graph(x):
 n=x.shape[0];a=np.eye(n);a[np.arange(n-1),np.arange(1,n)]=.8;a[np.arange(1,n),np.arange(n-1)]=.8;return csr_matrix(a)
def small_dense(x):return np.exp(-.2*(np.arange(5)[:,None]-np.arange(5)[None,:])**2)
def small_sparse(x):return csr_matrix(small_dense(x))
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):
 m=last(m);return -m.n_features_in_-.01*m.n_components
def cases():
 for family,storage,aff,solver,components in itertools.product(range(3),range(2),range(8),range(2),[1,2]):
  yield dict(family=family,storage=storage,affinity=aff,solver=solver,components=components)
 for family,storage,solver in itertools.product(range(3),range(2),range(2)):
  for aff,components in [(4,4),(5,3)]:yield dict(family=family,storage=storage,affinity=aff,solver=solver,components=components)
 for family,aff,solver in itertools.product([3,4],[0,1,6],range(2)):
  yield dict(family=family,storage=0,affinity=aff,solver=solver,components=2)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._spectral_embedding','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._validation','sklearn.metrics.pairwise']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in modules]};digest=sha(a.executable)
 t=np.arange(1,19);x=np.column_stack([np.sin(.31*t)+.1*t,np.cos(.17*t),np.sin(.53*t)]);similarity=rbf_kernel(x,gamma=.4)
 inventory=list(cases());requests=[];expected=[];notes=0
 for number,c in enumerate(inventory):
  family,storage,aff,solver,components=[c[k] for k in ['family','storage','affinity','solver','components']]
  data=similarity.copy() if aff==6 else x.copy();affinity=[dense_graph,sparse_graph,asymmetric_graph,chain_graph,small_dense,small_sparse,'precomputed','rbf'][aff]
  model=SpectralEmbedding(n_components=components,random_state=42,gamma=.4,eigen_tol=1.e-10,eigen_solver=['arpack','lobpcg'][solver],affinity=affinity)
  if family in [1,4]:model=Pipeline([('embedding',model)])
  if family==2:model=Pipeline([('embedding',Pipeline([('embedding',model)]))])
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if family>=3:
    prefix='' if family==3 else 'embedding__';params={prefix+'affinity':(['precomputed',dense_graph] if aff==6 else [dense_graph,sparse_graph]),prefix+'n_components':[1,2]}
    search=GridSearchCV(model,params,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,params,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
    search.fit(data);model=search.best_estimator_
   else:model.fit_transform(csr_matrix(data) if storage else data)
  notes+=len(caught);fitted=last(model);graph=fitted.affinity_matrix_;graph=graph.toarray() if issparse(graph) else graph
  row=[[int(fitted.n_features_in_),*fitted.embedding_.shape],graph.ravel(order='F').tolist(),fitted.embedding_.ravel(order='F').tolist()]
  row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]]);expected.append(row)
  requests.append(' '.join(map(str,[len(data),data.shape[1],family,storage,aff,solver,components]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in data)+'\n')
  if (number+1)%50==0:print('Prepared embedding callbacks',number+1,flush=True)
 run=subprocess.run([a.executable],input=''.join(requests),capture_output=True,text=True);a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1500:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0;unresolved=[];diagnostics=[]
 for c,want in zip(inventory,expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   equal=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-7,atol=3e-9) if field==2 else np.allclose(got,w,rtol=5e-13,atol=5e-13) if field in [1,3,5] else np.array_equal(got,w))
   if not equal:
    item=dict(c,field=field,actual=got.tolist(),expected=w,max_error=float(np.max(abs(got-w))) if got.shape==(len(w),) else None)
    differences.append(item);diagnostic=None
    if field==2 and got.shape==(len(w),):
     _,n,k=want[0];A=got.reshape(n,k,order='F');B=np.asarray(w).reshape(n,k,order='F')
     signs=np.where(np.sum(A*B,axis=0)<0,-1,1);flipped=np.flatnonzero(signs<0)
     gaps=[]
     for j in flipped:
      aa=np.sort(abs(A[:,j]));bb=np.sort(abs(B[:,j]))
      gaps.append(dict(column=int(j),native_gap=float(aa[-1]-aa[-2]),source_gap=float(bb[-1]-bb[-2]),scale=float(max(aa[-1],bb[-1]))))
     aligned=float(np.max(abs(A*signs-B)));gram=float(np.max(abs(A@A.T-B@B.T)))
     graph=np.asarray(want[1]).reshape(n,n,order='F')
     reflection_graph_error=float(np.max(abs(graph-graph[::-1,::-1])))
     oddness=[float(max(np.max(abs(A[:,j]+A[::-1,j])),np.max(abs(B[:,j]+B[::-1,j])))) for j in flipped]
     # An odd eigenvector of a reflection-symmetric graph has paired absolute
     # maxima. Certify that symmetry independently of the tiny argmax gaps.
     reflection_ties=reflection_graph_error<5e-13 and all(v<3e-9 for v in oddness)
     roundoff_ties=all(max(q['native_gap'],q['source_gap'])<=64*np.finfo(float).eps*q['scale'] for q in gaps)
     if len(flipped) and aligned<3e-9 and gram<3e-9 and (reflection_ties or roundoff_ties):
      diagnostic=dict(c,kind='column_signs_at_maximum_absolute_value_ties',flipped_columns=flipped.tolist(),aligned_max_error=aligned,gram_max_error=gram,tie_gaps=gaps,reflection_graph_error=reflection_graph_error,reflection_oddness=oddness,reflection_ties=reflection_ties)
    if diagnostic is None:unresolved.append(item)
    else:diagnostics.append(diagnostic)
 assert next(lines,None) is None
 assert sha(a.executable)==digest and all(sha(p)==h for p,h in sources.items())
 a.report.write_text(json.dumps(dict(status='failed' if unresolved else 'passed_with_recorded_sign_differences' if differences else 'passed',configurations=len(inventory),groups=groups,differences=differences,unresolved_differences=unresolved,sign_diagnostics=diagnostics,source_warnings=notes,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__),inventory=inventory,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest()),indent=2)+'\n')
 assert not unresolved,[(d['family'],d['storage'],d['affinity'],d['solver'],d['components'],d['field'],d['max_error']) for d in unresolved[:20]]
 print(len(inventory),'embedding callback configurations;',groups,'groups;',len(differences),'raw sign differences;',len(unresolved),'unresolved groups',flush=True)
if __name__=='__main__':main()
