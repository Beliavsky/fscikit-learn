"""Direct sklearn 1.6.1 serial borrowed RandomState execution and state tails."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
import sklearn.manifold._mds as source
from sklearn.manifold import MDS,smacof
from sklearn.metrics import euclidean_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 frozen={str(args.executable):sha(args.executable),source.__file__:sha(source.__file__),__file__:sha(__file__)}
 requests=[];expected=[];inventory=[];warnings_count=0
 data=np.random.RandomState(882)
 for n,k,initial,runs,limit,api in itertools.product([7,17],[1,3],[0,2],[1,3],[1,12],range(4)):
  modes=[(True,1),(False,1),(False,2)]+([] if api==1 else [(False,0)])
  for metric,norm in modes:
   number=len(inventory);seed=[0,42][number%2];predraw=[0,1,5][number%3]
   x=data.normal(size=(n,3));d=euclidean_distances(x)
   # Nonmetric constraints also cover omitted zero dissimilarities and ties.
   if not metric and number%3==0:d=np.round(d);np.fill_diagonal(d,0.)
   inputs=x if api==3 else d;init=data.normal(size=(n,initial)) if initial else None
   rng=np.random.RandomState(seed);rng.normal(size=predraw)
   normalized='auto' if norm==0 else norm==2
   options=dict(n_components=k,n_init=runs,max_iter=limit,eps=0.,metric=metric,normalized_stress=normalized,random_state=rng,n_jobs=1)
   model=MDS(**options,dissimilarity='euclidean' if api==3 else 'precomputed') if api>=2 else None
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always')
    for repeat in range(3):
     if api>=2:
      if repeat%2==0:z=model.fit_transform(inputs,init=init)
      else:model.fit(inputs,init=init);z=model.embedding_
      stress,iterations=model.stress_,model.n_iter_
     else:z,stress,iterations=smacof(inputs,init=init,return_n_iter=True,**options)
     expected.append([[n,z.shape[1],int(iterations)],z.ravel(order='F').tolist(),[float(stress)],rng.normal(size=8).tolist(),rng.uniform(size=8).tolist(),rng.randint(0,2**32,size=8,dtype=np.uint32).tolist()])
   warnings_count+=len(caught)
   inventory.append(dict(n=n,k=k,initial=initial,runs=runs,limit=limit,api=api,metric=metric,norm=norm,seed=seed,predraw=predraw,repeats=3))
   header=[n,inputs.shape[1],k,initial,seed,predraw,runs,limit,int(metric),norm,api,3,0.]
   lines=[' '.join(map(str,header))]+[' '.join(format(v,'.17g') for v in row) for row in inputs]
   if init is not None:lines+=[' '.join(format(v,'.17g') for v in row) for row in init]
   requests.append('\n'.join(lines)+'\n')
 request=''.join(requests)
 process=subprocess.run([str(args.executable)],input=request,capture_output=True,text=True)
 args.report.with_suffix('.stderr.log').write_text(process.stderr)
 assert process.returncode==0,(process.returncode,process.stdout[-1000:],process.stderr[-2500:])
 rows=iter(process.stdout.splitlines());differences=[];groups=0
 for index,want in enumerate(expected):
  for field,target in enumerate(want):
   actual=np.fromstring(next(rows),sep=' ');target=np.asarray(target);groups+=1
   exact=field in [0,4,5]
   same=actual.shape==target.shape and (np.array_equal(actual,target) if exact else np.allclose(actual,target,rtol=3e-7 if field in [1,2] else 1e-14,atol=3e-8 if field in [1,2] else 1e-14,equal_nan=True))
   if not same:differences.append(dict(configuration=index//3,repeat=index%3,field=field,actual=actual.tolist(),expected=target.tolist()))
 assert next(rows,None)is None
 assert all(sha(p)==h for p,h in frozen.items())
 report=dict(status='failed' if differences else 'passed',configurations=len(inventory),fits=len(expected),groups=groups,source_warnings=warnings_count,differences=differences,inventory=inventory,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(process.stdout.encode()).hexdigest(),scope='serial n_jobs=1; passed legacy_random_state; repeated functional/estimator calls, explicit init, cached Gaussian state, normal/uniform/uint32 tails; integer constructor and process-global None policies unchanged')
 args.report.write_text(json.dumps(report,indent=2)+'\n')
 assert not differences,[(d['configuration'],d['repeat'],d['field'])for d in differences[:20]]
 print(len(inventory),'borrowed MDS/SMACOF configurations;',len(expected),'fits;',groups,'groups PASS',flush=True)
if __name__=='__main__':main()
