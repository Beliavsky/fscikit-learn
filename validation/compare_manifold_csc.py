"""CSC estimator/function overloads against sklearn 1.6.1 and raw CSC storage."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csc_matrix
from sklearn.decomposition import KernelPCA
from sklearn.manifold import Isomap,TSNE,SpectralEmbedding,spectral_embedding
from sklearn.cluster import SpectralClustering,spectral_clustering
from sklearn.metrics.pairwise import rbf_kernel,euclidean_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def columns(a,mode):
 data=[];indices=[];ptr=[0]
 for j in range(a.shape[1]):
  for i in (range(a.shape[0]) if mode==0 else reversed(range(a.shape[0]))):
   if mode==0:data.append(a[i,j]);indices.append(i)
   else:data.extend([a[i,j] if mode==1 else .6*a[i,j],0. if mode==1 else .4*a[i,j],0.]);indices.extend([i,i,i])
  ptr.append(len(data))
 return csc_matrix((np.array(data+[np.nan]),np.array(indices+[0]),np.array(ptr)),shape=a.shape)
def cases():
 for kind in range(5):
  solvers=range(3) if kind==0 else [0,1] if kind in [1,2] else [1,2]
  variants=range(4) if kind in [0,2] else range(3)
  for solver,variant,storage,entry,borrow in itertools.product(solvers,variants,range(3),range(2),range(2)):
   yield dict(kind=kind,solver=solver,variant=variant,storage=storage,entry=entry,borrow=borrow,train=2,query=2)
 for kind,solver,storage,borrow in itertools.product([3,4],[1,2],range(3),range(2)):
  yield dict(kind=kind,solver=solver,variant=2,storage=storage,entry=2,borrow=borrow,train=2,query=2)
 for kind,solver,variant,pair in itertools.product([0,1],[0,1],[0,1],[(0,2),(1,2),(2,0),(2,1)]):
  yield dict(kind=kind,solver=solver,variant=variant,storage=1,entry=1,borrow=1,train=pair[0],query=pair[1])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 names=['sklearn.decomposition._kernel_pca','sklearn.manifold._isomap','sklearn.manifold._t_sne','sklearn.manifold._spectral_embedding','sklearn.cluster._spectral']
 frozen={m.__file__:sha(m.__file__)for m in [importlib.import_module(n)for n in names]};frozen.update({str(a.executable):sha(a.executable),__file__:sha(__file__)})
 data=np.random.RandomState(779);base=data.normal(scale=.3,size=(18,3));query=base[:4]+.003
 inventory=list(cases());accepted=[];expected=[];requests=[];rejected=[];notes=0
 for number,c in enumerate(inventory):
  kind,variant,solver,entry,storage,borrow=[c[k]for k in ['kind','variant','solver','entry','storage','borrow']]
  x=base.copy();q=query.copy()
  precomputed=variant==3 if kind in [0,2] else variant==2
  if precomputed:
   x=euclidean_distances(base) if kind in [1,2] else rbf_kernel(base,gamma=.4)
   q=euclidean_distances(query,base) if kind in [1,2] else rbf_kernel(query,base,gamma=.4)
  col=columns(x,storage);qcol=columns(q,storage)
  inputs=x.copy() if c['train']==0 else col.tocsr() if c['train']==1 else col.copy()
  test=q.copy() if c['query']==0 else qcol.tocsr() if c['query']==1 else qcol.copy()
  rng=np.random.RandomState(42)
  if borrow:rng.normal()
  state=rng if borrow else 42
  algorithm=['dense','arpack','randomized'][solver] if kind==0 else ['dense','arpack'][solver] if kind in [1,2] else ['','arpack','lobpcg'][solver]
  error=None;row=None
  try:
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always')
    if kind==0:
     model=KernelPCA(n_components=2,eigen_solver=algorithm,kernel=['rbf','linear','poly','precomputed'][variant],gamma=.4,random_state=state)
     if entry==0:model.fit(inputs);z=model.transform(inputs)
     else:z=model.fit_transform(inputs)
     projection=model.transform(test);meta=model.eigenvalues_.tolist()
    elif kind==1:
     model=Isomap(n_components=2,n_neighbors=4,eigen_solver=algorithm,metric=['euclidean','minkowski','precomputed'][variant],metric_params={'p':1.}if variant==1 else None)
     # Isomap forwards its random state only into KernelPCA in the native API;
     # use sklearn's seeded process-global stream for its ARPACK start.
     if borrow:np.random.set_state(rng.get_state())
     else:np.random.seed(0)
     if entry==0:model.fit(inputs);z=model.transform(inputs)
     else:z=model.fit_transform(inputs)
     if borrow:rng.set_state(np.random.get_state())
     projection=model.transform(test);meta=model.dist_matrix_.ravel(order='F').tolist()
    elif kind==2:
     options=dict(n_components=2,method=['exact','barnes_hut'][solver],init='random',random_state=state,perplexity=2.5,early_exaggeration=1.,learning_rate=.1,min_grad_norm=1.,max_iter=300)
     options.update(metric='precomputed' if variant==3 else 'minkowski' if variant in [1,2] else 'euclidean',metric_params={'p':3-variant}if variant in [1,2]else None)
     model=TSNE(**options)
     if entry==0:model.fit(inputs);z=model.embedding_
     else:z=model.fit_transform(inputs)
     projection=np.empty((0,0));meta=[float(model.n_iter_),float(model.kl_divergence_)]
    elif kind==3:
     if entry==2:z=spectral_embedding(inputs,n_components=2,eigen_solver=algorithm,eigen_tol=1.e-10,random_state=state)
     else:
      model=SpectralEmbedding(n_components=2,eigen_solver=algorithm,eigen_tol=1.e-10,random_state=state,gamma=.4,affinity=['rbf','nearest_neighbors','precomputed'][variant])
      if entry==0:model.fit(inputs);z=model.embedding_
      else:z=model.fit_transform(inputs)
     projection=np.empty((0,0));meta=[]
    else:
     assign='discretize'if variant==1 else 'cluster_qr'
     if entry==2:labels=spectral_clustering(inputs,n_clusters=3,n_init=3,eigen_solver=algorithm,eigen_tol=1.e-10,random_state=state,assign_labels=assign)
     else:
      model=SpectralClustering(n_clusters=3,n_init=3,eigen_solver=algorithm,eigen_tol=1.e-10,random_state=state,gamma=.4,affinity='precomputed'if variant==2 else 'rbf',assign_labels=assign)
      if entry==0:model.fit(inputs);labels=model.labels_
      else:labels=model.fit_predict(inputs)
     z=np.asarray(labels)[:,None];projection=np.empty((0,0));meta=[]
    row=[meta,[*z.shape,*projection.shape],z.copy(),projection.copy(),rng.normal(size=8).tolist(),rng.uniform(size=8).tolist(),rng.randint(0,2**32,size=8,dtype=np.uint32).tolist(),[1]]
  except (ValueError,TypeError)as e:error=dict(type=type(e).__name__,message=str(e))
  notes+=len(caught)
  header=[len(x),x.shape[1],len(q),kind,variant,solver,entry,storage,c['train'],c['query'],borrow]
  payload=' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in r)for r in np.vstack([x,q]))+'\n'
  if error is None:accepted.append(c);expected.append(row);requests.append(payload)
  else:rejected.append((payload,c,error))
  if (number+1)%64==0:print('Prepared CSC manifold',number+1,flush=True)
 request=''.join(requests);run=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr)
 if run.returncode:
  index=min(len(run.stdout.splitlines())//8,len(accepted)-1);a.report.with_suffix('.failure.json').write_text(json.dumps(accepted[index],indent=2));a.report.with_suffix('.failure_input.txt').write_text(requests[index])
  raise AssertionError((accepted[index],run.returncode,run.stdout[-1000:],run.stderr[-2500:]))
 lines=iter(run.stdout.splitlines());differences=[];permutations=[];coordinate=[];groups=0
 for c,want in zip(accepted,expected):
  got=[np.fromstring(next(lines),sep=' ')for _ in want];groups+=8
  for field in [0,1,4,5,6,7]:
   w=want[field];same=got[field].shape==(len(w),)and(np.array_equal(got[field],w)if field in [1,5,6,7]else np.allclose(got[field],w,rtol=3e-7 if field==0 else 1e-14,atol=3e-8 if field==0 else 1e-14,equal_nan=True))
   if not same:differences.append(dict(c,field=field,actual=got[field].tolist(),expected=w))
  Z=got[2].reshape(want[2].shape,order='F');W=np.asarray(want[2],dtype=np.float64)
  if c['kind']==4:
   if not np.array_equal(Z,W):
    if np.array_equal(Z[:,0,None]==Z[:,0],W[:,0,None]==W[:,0]):permutations.append(c)
    else:differences.append(dict(c,field='partition'))
  else:
   if not np.allclose(Z,W,rtol=3e-7,atol=3e-8):coordinate.append(c)
   if not np.allclose(Z@Z.T,W@W.T,rtol=3e-7,atol=3e-8):differences.append(dict(c,field='training_geometry',max_error=float(np.max(abs(Z@Z.T-W@W.T)))))
  if want[3].size:
   Q=got[3].reshape(want[3].shape,order='F');R=np.asarray(want[3],dtype=np.float64)
   for field,u,v in [('query_geometry',Q@Q.T,R@R.T),('cross_geometry',Z@Q.T,W@R.T)]:
    if not np.allclose(u,v,rtol=3e-7,atol=3e-8):differences.append(dict(c,field=field,max_error=float(np.max(abs(u-v)))))
  else:assert not got[3].size
 assert next(lines,None)is None
 pairs=[]
 for payload,c,error in rejected:
  fail=subprocess.run([str(a.executable)],input=payload,capture_output=True,text=True);output=fail.stdout+fail.stderr
  if not(fail.returncode and 'fscikit-learn:'in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):differences.append(dict(c,field='rejection',source_error=error,native_returncode=fail.returncode,native_output=output))
  pairs.append(dict(case=c,source_error=error,native_returncode=fail.returncode,native_output=output))
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed'if differences else 'passed',configurations=len(inventory),accepted=len(accepted),matching_rejections=len(pairs),groups=groups,differences=differences,label_permutations=permutations,raw_coordinate_differences=coordinate,rejections=pairs,inventory=inventory,source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d['kind'],d['storage'],d['variant'],d['solver'],d['field'])for d in differences[:30]]
 print(len(inventory),'CSC manifold configurations;',len(accepted),'accepted;',len(pairs),'matching rejections PASS',flush=True)
if __name__=='__main__':main()
