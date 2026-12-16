"""Public spectral embedding borrowed RandomState routes versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from sklearn.manifold import SpectralEmbedding,spectral_embedding
from sklearn.metrics.pairwise import rbf_kernel,euclidean_distances
import sklearn.manifold._spectral_embedding as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense_graph(x):return rbf_kernel(x,gamma=.4)
def sparse_graph(x):return csr_matrix(dense_graph(x))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 frozen={str(a.executable):sha(a.executable),source.__file__:sha(source.__file__),__file__:sha(__file__)}
 requests=[];rejected=[];expected=[];inventory=[];accepted_inventory=[];notes=0;data=np.random.RandomState(833)
 for n,k,storage,solver,api in itertools.product([8,36],[1,2],range(2),range(2),range(7)):
  for norm,drop in (itertools.product(range(2),range(2)) if api==0 else [(1,1)]):
   number=len(inventory);seed=[0,42][number%2];predraw=[0,1,5][number%3]
   features=data.normal(size=(n,3));x=rbf_kernel(features,gamma=.4) if api in [0,1] else euclidean_distances(features) if api==6 else features
   x=csr_matrix(x) if storage else x
   rng=np.random.RandomState(seed);rng.normal(size=predraw)
   algorithm=['arpack','lobpcg'][solver]
   model=None
   if api>0:model=SpectralEmbedding(n_components=k,random_state=rng,eigen_solver=algorithm,eigen_tol=1.e-10,gamma=.4,n_neighbors=min(7,n-1),affinity=['','precomputed','rbf',dense_graph,sparse_graph,'nearest_neighbors','precomputed_nearest_neighbors'][api])
   observed=[];source_error=None
   try:
    with warnings.catch_warnings(record=True)as caught:
     warnings.simplefilter('always')
     for repeat in range(3):
      if api==0:z=spectral_embedding(x,n_components=k,random_state=rng,eigen_solver=algorithm,eigen_tol=1.e-10,norm_laplacian=bool(norm),drop_first=bool(drop))
      elif repeat%2==0:z=model.fit_transform(x)
      else:model.fit(x);z=model.embedding_
      observed.append([[*z.shape],z.copy(),rng.normal(size=8),rng.uniform(size=8),rng.randint(0,2**32,size=8,dtype=np.uint32), (x.toarray() if storage else x).copy() if api==0 else (model.affinity_matrix_.toarray() if hasattr(model.affinity_matrix_,'toarray') else model.affinity_matrix_.copy())])
   except ValueError as error:source_error=str(error)
   notes+=len(caught)
   inventory.append(dict(n=n,k=k,storage=storage,solver=solver,api=api,norm=norm,drop=drop,seed=seed,predraw=predraw,repeats=3))
   dense=x.toarray() if storage else x
   header=[n,dense.shape[1],k,storage,api,solver,norm,drop,seed,predraw,3]
   payload=' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in dense)+'\n'
   if source_error is not None:
    assert not observed
    rejected.append((payload,inventory[-1],source_error))
   else:
    expected.extend(observed);requests.append(payload);accepted_inventory.append(inventory[-1])
 request=''.join(requests);p=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(p.stderr)
 assert p.returncode==0,(p.returncode,p.stdout[-1000:],p.stderr[-3000:])
 lines=iter(p.stdout.splitlines());differences=[];raw=[];groups=0;negative_controls=0;basis_differences=[]
 for index,want in enumerate(expected):
  got=[np.fromstring(next(lines),sep=' ')for _ in want];groups+=len(want)
  if not np.array_equal(got[0],want[0]):differences.append(dict(case=index,field='shape'));continue
  z=got[1].reshape(want[0],order='F');target=want[1]
  if not np.allclose(z,target,rtol=3e-7,atol=3e-8):raw.append(dict(configuration=index//3,repeat=index%3,max_error=float(np.max(abs(z-target)))))
  geometry=target@target.T
  affinity=want[5]
  native_affinity=got[5].reshape(affinity.shape,order='F')
  if not np.allclose(native_affinity,affinity,rtol=3e-7,atol=3e-8):differences.append(dict(configuration=index//3,repeat=index%3,field='affinity'))
  if not np.allclose(z@z.T,geometry,rtol=3e-7,atol=3e-8):
   case=accepted_inventory[index//3];L,dd=laplacian(affinity,normed=bool(case['norm']),return_diag=True)
   if case['norm']:np.fill_diagonal(L,1.)
   scale=dd if case['norm'] else np.ones(len(L));values=np.linalg.eigvalsh(L);first=case['drop'];last=first+case['k']
   boundary=(first>0 and abs(values[first]-values[first-1])<3e-8) or (last<len(values) and abs(values[last]-values[last-1])<3e-8)
   def certificate(v):
    U=v*scale[:,None];ritz=U.T@L@U
    orthogonal=float(np.linalg.norm(U.T@U-np.eye(U.shape[1])))
    residual=float(np.linalg.norm(L@U-U@ritz)/(1+np.linalg.norm(L)))
    eigenvalues=np.linalg.eigvalsh(ritz)
    valid=orthogonal<3e-7 and residual<3e-7 and np.allclose(eigenvalues,values[first:last],rtol=3e-7,atol=3e-8)
    return dict(valid=bool(valid),orthogonality=orthogonal,residual=residual,ritz=eigenvalues.tolist())
   native=certificate(z);reference=certificate(target)
   assert not certificate(2*z)['valid']
   if boundary and native['valid'] and reference['valid']:
    basis_differences.append(dict(configuration=index//3,repeat=index%3,max_geometry_error=float(np.max(abs(z@z.T-geometry))),native=native,reference=reference,negative_control_rejected=True))
   else:differences.append(dict(configuration=index//3,repeat=index%3,field='geometry',native=native,reference=reference,boundary=bool(boundary)))
  assert not np.allclose(4*geometry,geometry,rtol=3e-7,atol=3e-8);negative_controls+=1
  for field in [2,3,4]:
   same=np.array_equal(got[field],want[field]) if field in [3,4] else np.allclose(got[field],want[field],rtol=1e-14,atol=1e-14)
   if not same:differences.append(dict(configuration=index//3,repeat=index%3,field=field,actual=got[field].tolist(),expected=want[field].tolist()))
 assert next(lines,None)is None
 rejection_checks=[]
 for payload,case,error in rejected:
  failure=subprocess.run([str(a.executable)],input=payload,capture_output=True,text=True)
  output=failure.stdout+failure.stderr
  assert failure.returncode and 'spectral iterative LOBPCG rejects a single embedding vector' in output and 'fscikit-learn:' in output,(case,output)
  assert not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  rejection_checks.append(dict(case=case,source_error=error,native_returncode=failure.returncode,native_output=output))
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed_with_basis_differences' if basis_differences else 'passed',basis_differences=basis_differences,configurations=len(inventory),accepted_configurations=len(accepted_inventory),matching_rejections=len(rejection_checks),rejection_checks=rejection_checks,accepted_inventory=accepted_inventory,fits=len(expected),groups=groups,negative_controls=negative_controls,differences=differences,raw_coordinate_differences=raw,inventory=inventory,source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),scope='serial ARPACK/LOBPCG; dense/CSR functional and estimator routes; named and whole-input callable affinities; consecutive borrowed-state calls; no eigenvector sign/basis parity claim'),indent=2)+'\n')
 assert not differences,[(d.get('configuration'),d.get('repeat'),d['field'])for d in differences[:20]]
 print(len(inventory),'spectral borrowed-state configurations;',len(expected),'fits;',len(raw),'raw coordinate differing fits PASS',flush=True)
if __name__=='__main__':main()
