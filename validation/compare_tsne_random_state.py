"""sklearn 1.6.1 TSNE borrowed stream initialization and post-fit state."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense(a):return a.toarray().ravel() if issparse(a) else a
def weighted(a,b):
 a,b=dense(a),dense(b);value=0.
 for j in range(len(a)):value+=(j%3+1)*abs(a[j]-b[j])
 return value

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._t_sne','sklearn.decomposition._pca','sklearn.utils.extmath']
 frozen={m.__file__:sha(m.__file__) for m in [importlib.import_module(n)for n in modules]};frozen.update({str(a.executable):sha(a.executable),__file__:sha(__file__)})
 data=np.random.RandomState(826);requests=[];rejected=[];inventory=[];accepted=[];expected=[];notes=0
 for n,p,k,storage,method,metric,initmode in itertools.product([18,42],[3,31],[1,2],range(2),range(2),range(3),range(4)):
  number=len(inventory);seed=[0,42][(number//4)%2];predraw=[0,1,5][number%3];control=int(number%7==0 and initmode!=1)
  x=data.normal(size=(n,p));x=pairwise_distances(x,metric=weighted) if metric==2 else x
  initial=data.normal(scale=.02,size=(n,k))
  collapsed=n==18 and p==3 and k==2 and storage==1 and method==1 and metric==0 and initmode==2
  if collapsed:initial[:]=.01;control=0
  inputs=csr_matrix(x) if storage else x.copy()
  if storage and metric==2:inputs.setdiag(0.)
  rng=np.random.RandomState(seed);rng.normal(size=predraw)
  model=TSNE(n_components=k,perplexity=2.5,early_exaggeration=1.,learning_rate=.1,min_grad_norm=0. if control else 1.,max_iter=300,init=initial.copy() if initmode in [2,3] else ['random','pca'][initmode],random_state=rng,method=['exact','barnes_hut'][method],metric=['euclidean',weighted,'precomputed'][metric],n_jobs=1)
  observed=[];error=None
  try:
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always')
    for repeat in range(3):
     if repeat%2==0:z=model.fit_transform(inputs.copy())
     else:model.fit(inputs.copy());z=model.embedding_
     observed.append([[int(model.n_features_in_),int(model.n_iter_),k],z.ravel(order='F').tolist(),[float(model.kl_divergence_),float(model.learning_rate_)],rng.normal(size=8).tolist(),rng.uniform(size=8).tolist(),rng.randint(0,2**32,size=8,dtype=np.uint32).tolist()])
  except (ValueError,TypeError)as e:error=dict(type=type(e).__name__,message=str(e))
  notes+=len(caught)
  case=dict(n=n,p=p,k=k,storage=storage,method=method,metric=metric,initmode=initmode,seed=seed,predraw=predraw,control=control,collapsed=collapsed,repeats=3)
  inventory.append(case)
  header=[n,x.shape[1],k,storage,method,metric,initmode,seed,predraw,control,3]
  payload=' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in x)+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in initial)+'\n'
  if error is not None:
   assert not observed;rejected.append((payload,case,error))
  else:accepted.append(case);requests.append(payload);expected.extend(observed)
  if len(inventory)%64==0:print('Prepared TSNE borrowed cases',len(inventory),flush=True)
 request=''.join(requests);run=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr)
 assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-3000:])
 lines=iter(run.stdout.splitlines());differences=[];groups=0
 for index,want in enumerate(expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   same=got.shape==(len(w),) and (np.array_equal(got,w) if field in [0,4,5] else np.allclose(got,w,rtol=3e-8 if field in [1,2] else 1e-14,atol=3e-8 if field in [1,2] else 1e-14,equal_nan=True))
   if not same:differences.append(dict(configuration=index//3,repeat=index%3,field=field,case=accepted[index//3],actual=got.tolist(),expected=w))
 assert next(lines,None)is None
 rejections=[]
 for payload,case,error in rejected:
  failure=subprocess.run([str(a.executable)],input=payload,capture_output=True,text=True);output=failure.stdout+failure.stderr
  assert failure.returncode and 'fscikit-learn:' in output and not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,output)
  rejections.append(dict(case=case,source_error=error,native_returncode=failure.returncode,native_output=output))
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),accepted_configurations=len(accepted),fits=len(expected),groups=groups,matching_rejections=len(rejections),rejections=rejections,differences=differences,inventory=inventory,accepted_inventory=accepted,full_trajectory_fits=3*sum(c['control'] for c in accepted),source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest(),scope='dense/CSR exact/Barnes-Hut random/PCA/explicit-array initialization; repeated borrowed streams; precomputed CSR includes explicit zero diagonal; no global None or parallel policies claimed'),indent=2)+'\n')
 assert not differences,[(d['case'],d['repeat'],d['field']) for d in differences[:15]]
 print(len(inventory),'TSNE borrowed configurations;',len(expected),'fits;',len(rejections),'matching rejections PASS',flush=True)
if __name__=='__main__':main()
