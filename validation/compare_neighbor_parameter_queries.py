"""Named neighbor kwargs: raw fitted queries, graphs and rejection phases."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor
import neighbor_parameter_reference as objects
ROOT=objects.ROOT;sha=objects.sha

def fixtures():
 index=0
 for model in range(5):
  families=[0,1,2] if model<2 else [3,4] if model<4 else list(range(5))
  for metric,variants in objects.CASES.items():
   for variant in variants:
    for storage in [0,1]:
     algorithms=['auto','brute','kd_tree','ball_tree'] if model==4 and storage==0 else ['brute']
     for algorithm,family,query_storage,implicit,seed in itertools.product(algorithms,families,[0,1],[0,1],[0,42]):
      yield dict(model=model,family=family,n=9,p=4,m=3,storage=storage,query_storage=query_storage,implicit=implicit,
       fit_k=2,query_k=-1 if index%2==0 else 3,fit_radius=.8,query_radius=0. if index%5==0 else 2.,
       metric=metric,power=3. if variant in ['p1','p2'] else 2.,parameter_case=variant,sort=index%2,
       mode='distance' if index%3 else 'connectivity',mutate=(index//2)%2,outputs=1+(index//4)%2,seed=seed,algorithm=algorithm)
      index+=1

def case_data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 return x,q

def stored(x,precomputed):return sp.csr_matrix(x)

def source(c,x,q):
 kinds=[KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor,NearestNeighbors]
 kwargs=dict(algorithm=c['algorithm'],metric=c['metric'],metric_params=objects.parameters(c['parameter_case'],c['p']),p=c['power'])
 kwargs.update(n_neighbors=c['fit_k']) if c['model']<2 or c['model']==4 else kwargs.update(radius=c['fit_radius'])
 if c['model']==4:kwargs.update(leaf_size=2,radius=c['fit_radius'])
 estimator=kinds[c['model']](**kwargs)
 targets=np.array([[((i+1)%3+3*j) if c['model']%2==0 else (2*(i+1)+j)/7 for j in range(1,c['outputs']+1)] for i in range(len(x))])
 train=stored(x,False) if c['storage'] else x
 if c['model']==4:estimator.fit(train)
 else:estimator.fit(train,targets[:,0] if c['outputs']==1 else targets)
 if c['mutate']:
  estimator.metric_params=objects.parameters('weighted',c['p']);estimator.metric='invalid';estimator.p=-1
  if c['model']<2 or c['model']==4:estimator.n_neighbors=min(3,c['n']-1)
  else:estimator.radius=c['query_radius']
  if c['model']==4:estimator.radius=c['query_radius']
 query=None if c['implicit'] else stored(q,False) if c['query_storage'] else q
 if c['family']==0:
  d,ids=estimator.kneighbors(query,n_neighbors=None if c['query_k']<0 else c['query_k'])
  values=[np.array(d.shape),d.ravel(),ids.ravel()+1]
 elif c['family'] in [1,2]:
  g=estimator.kneighbors_graph(query,n_neighbors=None if c['query_k']<0 else c['query_k'],mode=c['mode'])
  objects.check_source_graph(g)
  values=[np.array(g.shape),objects.checked_dense_graph(g).ravel()] if c['family']==2 else [np.array([*g.shape,g.nnz]),g.indptr+1,g.indices+1,g.data]
 elif c['family']==3:
  d,ids=estimator.radius_neighbors(query,radius=None if c['query_k']<0 else c['query_radius'],sort_results=bool(c['sort']))
  sizes=np.array([len(v) for v in ids]);pointers=np.r_[0,sizes.cumsum()]
  values=[np.array([len(ids),c['n'],int(sizes.sum())]),pointers+1,np.concatenate(ids).astype(int)+1,np.concatenate(d)]
 else:
  g=estimator.radius_neighbors_graph(query,radius=None if c['query_k']<0 else c['query_radius'],mode=c['mode'],sort_results=bool(c['sort']))
  values=[np.array([*g.shape,g.nnz]),g.indptr+1,g.indices+1,g.data]
 return values+[np.array([{'brute':0,'kd_tree':1,'ball_tree':2}[estimator._fit_method]])]

def request(c,x,q):
 m=0 if c['implicit'] else len(q)
 header=[c['model'],c['family'],len(x),x.shape[1],m,c['storage'],c['query_storage'],c['implicit'],c['fit_k'],c['query_k'],
  c['fit_radius'],c['query_radius'],c['metric'],c['power'],c['sort'],c['mode'],c['mutate'],c['outputs'],c['algorithm'],c['parameter_case']]
 rows=list(x)+([] if c['implicit'] else list(q))
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 paths=[Path(__file__),Path(objects.__file__),ROOT/'app/reference_neighbor_parameter_queries.f90',*objects.reference_inputs()]
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_neighbor_metric_params','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors','sklearn_distance_metrics','sklearn_pairwise_distances']]
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 cases=[];failures=[];groups=0;rejected=0;native_rejections=[];warnings_count=0
 for index,c in enumerate(fixtures()):
  x,q=case_data(c);wire=request(c,x,q);requests.update(wire.encode())
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:want=source(c,x,q)
   except objects.UnsafeSourceGraph as error:want=dict(unsafe_source_graph=error.details)
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as error:want=dict(error=objects.error_text(error))
   warnings_count+=len(caught)
  cases.append(dict(index=index,case=c,request=wire,want=want))
  if isinstance(want,list):
   for values in want:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 good=[v for v in cases if isinstance(v['want'],list)]
 bad=[v for v in cases if isinstance(v['want'],dict) and 'error' in v['want']]
 unsafe=[v for v in cases if isinstance(v['want'],dict) and 'unsafe_source_graph' in v['want']]
 batch_failures=[];unsafe_native=[]
 def compare(batch,run):
  nonlocal groups
  lines=run.stdout.splitlines();at=0
  if run.returncode or len(lines)!=sum(len(v['want']) for v in batch):
   failures.append(dict(index=batch[0]['index'],case=batch[0]['case'],error='execution or framing',returncode=run.returncode,stdout=run.stdout[-1500:],stderr=run.stderr[-1500:]))
   return
  for v in batch:
   for field,want in enumerate(v['want']):
    line=lines[at];at+=1
    try:actual=np.array([float(token) for token in line.split()])
    except ValueError:
     failures.append(dict(index=v['index'],case=v['case'],field=field,error='nonnumeric output',output=line));continue
    groups+=1;native.update(actual.tobytes())
    integer=field==len(v['want'])-1 or field==0 or (v['case']['family']==0 and field==2) or (v['case']['family'] not in [0,2] and field in [1,2])
    same=actual.shape==want.shape and (np.array_equal(actual,want) if integer else np.allclose(actual,want,rtol=2e-12,atol=2e-12,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
 for offset in range(0,len(good),32):
  batch=good[offset:offset+32];run=subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),text=True,capture_output=True)
  if run.returncode or len(run.stdout.splitlines())!=sum(len(v['want']) for v in batch):
   problem=dict(batch=offset,error='batch execution or framing',returncode=run.returncode,stdout=run.stdout[-1500:],stderr=run.stderr[-1500:])
   batch_failures.append(problem);failures.append(problem)
   # Retain the batch failure and rerun individually to avoid attributing one
   # rejected fixture's truncated output to every following fixture.
   for v in batch:
    compare([v],subprocess.run([str(args.executable)],input=v['request'],text=True,capture_output=True))
  else:compare(batch,run)
 print('Defined Source query comparisons complete:',len(good),'cases;',len(failures),'failure entries',flush=True)
 def reject(v):
  run=subprocess.run([str(args.executable)],input=v['request'],text=True,capture_output=True);return v,run
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for position,(v,run) in enumerate(pool.map(reject,bad),1):
   output=run.stdout+run.stderr
   if run.returncode and 'fscikit-learn:' in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):
    rejected+=1;native_rejections.append(dict(index=v['index'],returncode=run.returncode))
   else:failures.append(dict(index=v['index'],case=v['case'],field='rejection',returncode=run.returncode,output=output[-1500:]))
   if position%512==0:print('Query rejection checks:',position,'/',len(bad),flush=True)
  for v,run in pool.map(reject,unsafe):
   output=run.stdout+run.stderr
   safe=not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']) and (run.returncode==0 or 'fscikit-learn:' in output)
   unsafe_native.append(dict(index=v['index'],case=v['case'],source=v['want']['unsafe_source_graph'],request=v['request'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,safe_native_execution=safe,numerical_parity_claimed=False))
   if not safe:failures.append(dict(index=v['index'],case=v['case'],field='unsafe_source_graph_native_execution',returncode=run.returncode,output=output[-1500:]))
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.executable)==binary
 report=dict(status=('passed_with_limits' if unsafe else 'passed') if not failures else 'failed',configurations=len(cases),accepted=len(good)+len(unsafe),defined_accepted=len(good),unsafe_source_accepted=len(unsafe),unsafe_source_graphs=unsafe_native,batch_failures=batch_failures,matching_rejections=rejected,source_rejections=len(bad),groups=groups,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),accepted_indices=sorted(v['index'] for v in good+unsafe),defined_accepted_indices=[v['index'] for v in good],rejected_cases=[dict(index=v['index'],case=v['case'],error=v['want']['error']) for v in bad],native_rejections=native_rejections,sklearn=sklearn.__version__,warnings=warnings_count,no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','accepted_indices','defined_accepted_indices','rejected_cases','native_rejections','unsafe_source_graphs','batch_failures']})
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
