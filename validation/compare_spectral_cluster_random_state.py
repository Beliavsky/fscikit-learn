"""SpectralClustering borrowed RNG sharing versus installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.cluster import SpectralClustering,spectral_clustering
from sklearn.metrics.pairwise import rbf_kernel
from unittest.mock import patch
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense(a):return a.toarray().ravel() if issparse(a) else a
def kernel(a,b):return np.exp(-.4*np.sum((dense(a)-dense(b))**2))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.cluster._spectral','sklearn.manifold._spectral_embedding','sklearn.cluster._kmeans','sklearn.cluster._spectral']
 frozen={m.__file__:sha(m.__file__)for m in [importlib.import_module(n)for n in modules]};frozen.update({str(a.executable):sha(a.executable),__file__:sha(__file__)})
 capture_module=importlib.import_module('sklearn.cluster._spectral');original=capture_module._spectral_embedding
 requests=[];expected=[];inventory=[];notes=0;data=np.random.RandomState(819)
 for n,api,storage,solver,assignment,runs,components in itertools.product([18,42],range(4),range(2),range(2),range(3),[1,3],[0,2]):
  number=len(inventory);seed=[0,42][(number//2)%2];predraw=[0,1,5][number%3]
  group=np.arange(n)%3;x=data.normal(scale=.2,size=(n,3))+np.column_stack([group*1.5,group*.9,group*.3])
  values=rbf_kernel(x,gamma=.4) if api in [0,1] else x;inputs=csr_matrix(values) if storage else values
  rng=np.random.RandomState(seed);rng.normal(size=predraw)
  options=dict(n_clusters=3,n_components=components or None,n_init=runs,random_state=rng,eigen_solver=['arpack','lobpcg'][solver],eigen_tol=1.e-10,assign_labels=['kmeans','discretize','cluster_qr'][assignment])
  model=SpectralClustering(**options,affinity=['precomputed','precomputed','rbf',kernel][api],gamma=.4) if api else None
  captured={}
  def capture(*args,**kwargs):
   z=original(*args,**kwargs);captured['embedding']=z.copy();return z
  with warnings.catch_warnings(record=True)as caught,patch.object(capture_module,'_spectral_embedding',capture):
   warnings.simplefilter('always')
   for repeat in range(3):
    if api==0:labels=spectral_clustering(inputs.copy(),**options)
    elif repeat%2==0:labels=model.fit_predict(inputs.copy())
    else:model.fit(inputs.copy());labels=model.labels_
    z=captured['embedding'];affinity=None if api==0 else model.affinity_matrix_;affinity=affinity.toarray() if issparse(affinity) else affinity
    expected.append([labels.tolist(),z if api else np.empty((0,0)),affinity.ravel(order='F').tolist() if api else [],rng.normal(size=8).tolist(),rng.uniform(size=8).tolist(),rng.randint(0,2**32,size=8,dtype=np.uint32).tolist()])
  notes+=len(caught)
  inventory.append(dict(n=n,api=api,storage=storage,solver=solver,assignment=assignment,runs=runs,components=components,seed=seed,predraw=predraw,repeats=3))
  header=[n,values.shape[1],components,storage,api,solver,assignment,runs,seed,predraw,3]
  requests.append(' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in values)+'\n')
  if len(inventory)%64==0:print('Prepared spectral clustering RNG cases',len(inventory),flush=True)
 request=''.join(requests);run=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr);assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-3000:])
 lines=iter(run.stdout.splitlines());differences=[];permutations=[];raw_embeddings=[];groups=0
 for index,want in enumerate(expected):
  got=[np.fromstring(next(lines),sep=' ')for _ in want];groups+=len(want);case=inventory[index//3]
  labels=got[0];target=np.asarray(want[0])
  if not np.array_equal(labels,target):
   if labels.shape==target.shape and np.array_equal(labels[:,None]==labels,target[:,None]==target):permutations.append(dict(configuration=index//3,repeat=index%3,actual=labels.tolist(),expected=target.tolist()))
   else:differences.append(dict(configuration=index//3,repeat=index%3,field='partition',actual=labels.tolist(),expected=target.tolist()))
  if case['api']:
   Z=got[1].reshape(want[1].shape,order='F');W=want[1]
   if not np.allclose(Z@Z.T,W@W.T,rtol=3e-7,atol=3e-8):differences.append(dict(configuration=index//3,repeat=index%3,field='geometry',max_error=float(np.max(abs(Z@Z.T-W@W.T)))))
   if not np.allclose(Z,W,rtol=3e-7,atol=3e-8):raw_embeddings.append(dict(configuration=index//3,repeat=index%3,max_error=float(np.max(abs(Z-W)))))
  else:assert not got[1].size
  for field in [2,3,4,5]:
   same=got[field].shape==(len(want[field]),) and (np.array_equal(got[field],want[field]) if field in [4,5] else np.allclose(got[field],want[field],rtol=5e-13 if field==2 else 1e-14,atol=5e-13 if field==2 else 1e-14))
   if not same:differences.append(dict(configuration=index//3,repeat=index%3,case=case,field=field,actual=got[field].tolist(),expected=want[field]))
 assert next(lines,None)is None
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed_with_label_permutations' if permutations else 'passed',configurations=len(inventory),fits=len(expected),groups=groups,differences=differences,label_permutations=permutations,raw_embedding_differences=raw_embeddings,inventory=inventory,source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest(),scope='serial ARPACK/LOBPCG shared streams, kmeans/discretize/cluster_qr; dense/CSR functions and estimator named/precomputed/callable affinities; native dense extension excluded from Source parity claims'),indent=2)+'\n')
 assert not differences,[(d['configuration'],d['repeat'],d['field'])for d in differences[:20]]
 print(len(inventory),'spectral clustering borrowed configurations;',len(expected),'fits;',len(permutations),'label-permutation fits PASS',flush=True)
if __name__=='__main__':main()
