"""Raw sklearn graph transformer metrics, dispatch, storage and fitted snapshots."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.metrics import DistanceMetric
from sklearn.neighbors import KNeighborsTransformer,RadiusNeighborsTransformer
import sklearn.neighbors._graph as graph_source
import neighbor_parameter_reference as objects
import compare_neighbor_object_queries as object_queries
ROOT=objects.ROOT;sha=objects.sha
BASIC=['euclidean','l2','manhattan','cityblock','l1','chebyshev','minkowski','p','infinity',
 'cosine','sqeuclidean','haversine','braycurtis','canberra','hamming','dice','jaccard',
 'rogerstanimoto','russellrao','sokalmichener','sokalsneath','correlation','yule','nan_euclidean','precomputed']
OBJECT_BASIC=['euclidean','manhattan','chebyshev','haversine','braycurtis','canberra','hamming','dice',
 'jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath','matching','kulsinski']

def all_fixtures():
 index=0
 variants=[(name,v) for name,values in objects.CASES.items() for v in values]
 variants += [(name,'object_'+v) for name,values in objects.CASES.items() for v in values]
 variants += [(name,'none') for name in BASIC if name not in objects.CASES]
 variants += [(name,'object_none') for name in OBJECT_BASIC]
 for metric,variant in variants:
  for kind,algorithm,storage,query_storage,op,mode,mutate in itertools.product(range(2),
    ['auto','brute','kd_tree','ball_tree'],[0,1],[0,1],[0,1,2],['distance','connectivity'],[0,1]):
   if op==1 and mutate:continue
   c=dict(kind=kind,metric=metric,variant=variant,algorithm=algorithm,storage=storage,query_storage=query_storage,
    op=op,mode=mode,n=9,p=2 if metric=='haversine' else 4,m=3,k=2,radius=2.,
    power=3. if variant in ['p1','p2'] or (metric=='minkowski' and variant=='none') else 2.,
    mutate=mutate,seed=42 if (index//5)%2 else 0)
   index+=1
   yield c
   if metric=='braycurtis' and variant.startswith('object_') and (storage or query_storage):
    yield dict(c,defined_boundary=True)
 # Small odd n and counts at either side of n/2 exercise true auto thresholds.
 for kind,n,k,op in itertools.product(range(2),[2,3,5,9],[1,2,4],[0,1,2,3]):
  yield dict(kind=kind,metric='euclidean',variant='none',algorithm='auto',storage=0,query_storage=0,
   op=op,mode='distance',n=n,p=2,m=2,k=k,radius=1.,power=2.,mutate=0,seed=0)
 # Constructor powers are validated separately from dictionary overrides.
 for kind,metric,algorithm,power,query_storage in itertools.product(range(2),['minkowski','euclidean'],
   ['auto','brute','kd_tree','ball_tree'],[.5,float('inf'),float('nan'),0.,-1.],[0,1]):
  yield dict(kind=kind,metric=metric,variant='none',algorithm=algorithm,storage=0,query_storage=query_storage,
   op=0,mode='distance',n=9,p=4,m=3,k=2,radius=2.,power=power,mutate=0,seed=0)
 # Real NaNs exercise the live validation tag as well as the fitted kernel.
 for kind,storage,query_storage,op,mutate in itertools.product(range(2),[0,1],[0,1],[0,1,2,3],[0,1]):
  yield dict(kind=kind,metric='nan_euclidean',variant='none',algorithm='brute',storage=storage,
   query_storage=query_storage,op=op,mode='distance',n=9,p=4,m=3,k=2,radius=2.,power=2.,
   mutate=0 if op==1 else mutate,seed=0,nans=True)

def fixtures(smoke=False):
 for index,c in enumerate(all_fixtures()):
  if not smoke or index%37==0:yield c

def case_data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 if len(x)>2:x[2]=0
 if len(x)>1:x[1]=x[0]
 q[0]=x[0]
 if c.get('defined_boundary'):x[-1]=1;q[-1]=1
 if c.get('nans'):x[0,0]=np.nan;q[0,0]=np.nan
 if c['metric']=='precomputed':
  x=np.abs(x[:,None,:]-x[None,:,:]).sum(axis=2)
  q=np.abs(rng.normal(size=(c['m'],len(x))))
 return x,q

def stored(x,metric):
 if metric=='precomputed':
  return sp.csr_matrix((x.ravel(),np.tile(np.arange(x.shape[1]),len(x)),np.arange(len(x)+1)*x.shape[1]),shape=x.shape)
 return sp.csr_matrix(x)

def source(c,x,q):
 variant=c['variant'];is_object=variant.startswith('object_')
 params=objects.parameters(variant[7:] if is_object else variant,x.shape[1])
 metric=DistanceMetric.get_metric(c['metric'],**params) if is_object else c['metric']
 cls=KNeighborsTransformer if c['kind']==0 else RadiusNeighborsTransformer
 kwargs=dict(n_neighbors=c['k']) if c['kind']==0 else dict(radius=c['radius'])
 model=cls(**kwargs,metric=metric,p=c['power'],metric_params=None if is_object else params,
  algorithm=c['algorithm'],leaf_size=2,mode=c['mode'],n_jobs=1)
 train=stored(x,c['metric']) if c['storage'] else x
 model.fit(train)
 if c['mutate']:
  model.metric='invalid';model.p=-1;model.algorithm='invalid';model.leaf_size=-1
  model.metric_params=objects.parameters('weighted',x.shape[1])
  if c['kind']==0:model.n_neighbors=min(3,len(x)-2)
  else:model.radius=c['radius']/2
 if c['op']==1:g=model.fit_transform(train)
 elif c['op']==2:g=model.transform(None)
 elif c['op']==3:g=model.transform(train)
 else:g=model.transform(stored(q,c['metric']) if c['query_storage'] else q)
 objects.check_source_graph(g)
 if is_object and c['metric']=='braycurtis':
  info=dict(c,implicit=int(c['op']!=0))
  pairs=object_queries.undefined_source_pairs(info,x,x if c['op'] else q)
  if pairs:
   error=objects.UnsafeSourceGraph(g)
   error.details.update(reason='Source sparse Bray-Curtis reads beyond owned row storage',undefined_pairs=pairs)
   raise error
 return [np.array([*g.shape,g.nnz]),g.indptr+1,g.indices+1,g.data,
  np.array([{'brute':0,'kd_tree':1,'ball_tree':2}[model._fit_method]])]

def request(c,x,q):
 head=[c['kind'],len(x),x.shape[1],len(q),c['storage'],c['query_storage'],c['op'],c['k'],c['radius'],
  c['power'],c['metric'],c['mode'],c['algorithm'],c['variant'],c['mutate']]
 return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*q])+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 paths=[Path(__file__),Path(objects.__file__),ROOT/'app/reference_neighbor_graph_metrics.f90',*objects.reference_inputs()]
 paths += [Path(graph_source.__file__),Path(object_queries.__file__)]
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_neighbor_graph','sklearn_neighbor_sparse_query','sklearn_neighbor_metric_params','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors','sklearn_distance_metrics','sklearn_pairwise_distances']]
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 running=dict(status='running',scope='smoke' if args.smoke else 'full',phase='source_fixtures',
  full_validation_complete=False,inputs=frozen,executable_sha256=binary,no_substitutions=True)
 args.report.write_text(json.dumps(running,indent=2)+'\n')
 args.report.with_name(args.report.stem+'_defined_checkpoint.json').write_text(json.dumps(running,indent=2)+'\n')
 cases=[];failures=[];groups=0;rejected=0;native_rejections=[];warnings_count=0
 for index,c in enumerate(fixtures(args.smoke)):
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
    integer=field in [0,1,2,4]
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
 assert all(sha(path)==h for path,h in frozen.items()) and sha(args.executable)==binary
 checkpoint=dict(status='failed' if failures else 'defined_passed',scope='smoke' if args.smoke else 'full',
  phase='defined_comparisons',full_validation_complete=False,configurations=len(cases),defined_accepted=len(good),
  source_rejections=len(bad),unsafe_source_accepted=len(unsafe),groups=groups,failures=failures,batch_failures=batch_failures,
  rejection_checks_complete=False,source_limit_native_checks_complete=False,inputs=frozen,executable_sha256=binary,
  input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),no_substitutions=True)
 args.report.with_name(args.report.stem+'_defined_checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
 if failures:
  args.report.write_text(json.dumps(checkpoint,indent=2)+'\n')
  print('Stopped after defined-result failures; rejection and Source-limit checks remain incomplete',flush=True)
  raise SystemExit(1)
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
 report=dict(scope='smoke' if args.smoke else 'full',status=('passed_with_limits' if unsafe else 'passed') if not failures else 'failed',configurations=len(cases),accepted=len(good)+len(unsafe),defined_accepted=len(good),unsafe_source_accepted=len(unsafe),unsafe_source_graphs=unsafe_native,batch_failures=batch_failures,matching_rejections=rejected,source_rejections=len(bad),groups=groups,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),accepted_indices=sorted(v['index'] for v in good+unsafe),defined_accepted_indices=[v['index'] for v in good],rejected_cases=[dict(index=v['index'],case=v['case'],error=v['want']['error']) for v in bad],native_rejections=native_rejections,sklearn=sklearn.__version__,warnings=warnings_count,no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','accepted_indices','defined_accepted_indices','rejected_cases','native_rejections','unsafe_source_graphs','batch_failures']})
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
