"""Strict raw supervised fitted queries/graphs against sklearn 1.6.1."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import scipy.sparse as sp
import sklearn
import sklearn.neighbors._base as base
import sklearn.neighbors._classification as classification
import sklearn.neighbors._regression as regression
import sklearn.metrics.pairwise as pairwise_source
import sklearn.utils.validation as validation_source
import scipy.sparse._csr as csr_source
import scipy.sparse._compressed as compressed_source
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor
from sklearn.metrics import pairwise_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
 index=0
 for model in range(4):
  families=[0,1,2] if model<2 else [3,4]
  radii=[.6] if model<2 else [0.,.6,2.,float('inf')]
  sorts=[0] if model<2 else [0,1]
  for metric,storage,query_storage,implicit,family,radius,sort,seed in itertools.product(
    ['euclidean','manhattan','minkowski','chebyshev','cosine','precomputed'],[0,1],[0,1],[0,1],families,radii,sorts,[0,42]):
   yield dict(model=model,family=family,n=9,p=3,m=3,storage=storage,query_storage=query_storage,implicit=implicit,
    fit_k=2,query_k=(-1 if index%2==0 else 3),fit_radius=radius,query_radius=radius/2,
    metric=metric,power=1.5 if metric=='minkowski' else 2.,sort=sort,mode='distance' if index%3 else 'connectivity',
    mutate=(index//2)%2,outputs=1+(index//4)%2,seed=seed)
   index+=1
 # Invalid query controls remain errors on fitted estimators.
 for model in range(4):
  for invalid in ['negative_control','bad_mode','query_nan']:
   yield dict(model=model,family=1 if model<2 else 4,n=9,p=3,m=3,storage=0,query_storage=0,implicit=0,
    fit_k=2,query_k=(0 if invalid=='negative_control' else 2) if model<2 else 1,fit_radius=1.,query_radius=-1. if invalid=='negative_control' else 1.,
    metric='euclidean',power=2.,sort=0,mode='invalid' if invalid=='bad_mode' else 'distance',mutate=0,outputs=1,seed=0,invalid=invalid)

def case_data(c):
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],3));x[1]=x[0];x[2,0]=0
 q=rng.normal(size=(c['m'],3));q[0]=x[0]
 if c['metric']=='precomputed':q=pairwise_distances(q,x);x=pairwise_distances(x)
 if c.get('invalid')=='query_nan':q[-1,-1]=np.nan
 return x,q

def stored(x,precomputed):
 if precomputed:
  return sp.csr_matrix((x.ravel().copy(),np.tile(np.arange(x.shape[1]),len(x)),np.arange(len(x)+1)*x.shape[1]),shape=x.shape)
 return sp.csr_matrix(x)

def source(c,x,q):
 kinds=[KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor]
 kwargs=dict(algorithm='brute',metric=c['metric'],p=c['power'])
 kwargs.update(n_neighbors=c['fit_k']) if c['model']<2 else kwargs.update(radius=c['fit_radius'])
 estimator=kinds[c['model']](**kwargs)
 targets=np.array([[((i+1)%3+3*j) if c['model']%2==0 else (2*(i+1)+j)/7 for j in range(1,c['outputs']+1)] for i in range(len(x))])
 estimator.fit(stored(x,c['metric']=='precomputed') if c['storage'] else x,targets[:,0] if c['outputs']==1 else targets)
 if c['mutate']:
  estimator.metric='invalid';estimator.p=-1;estimator.weights='invalid'
  if c['model']<2:estimator.n_neighbors=min(3,c['n']-1)
  else:estimator.radius=c['query_radius']
 query=None if c['implicit'] else stored(q,c['metric']=='precomputed') if c['query_storage'] else q
 if c['family']==0:
  d,ids=estimator.kneighbors(query,n_neighbors=None if c['query_k']<0 else c['query_k'])
  return [np.array(d.shape),d.ravel(),ids.ravel()+1]
 if c['family'] in [1,2]:
  g=estimator.kneighbors_graph(query,n_neighbors=None if c['query_k']<0 else c['query_k'],mode=c['mode'])
  if c['family']==2:return [np.array(g.shape),g.toarray().ravel()]
 elif c['family']==3:
  d,ids=estimator.radius_neighbors(query,radius=None if c['query_k']<0 else c['query_radius'],sort_results=bool(c['sort']))
  sizes=np.array([len(v) for v in ids]);pointers=np.r_[0,sizes.cumsum()]
  return [np.array([len(ids),c['n'],int(sizes.sum())]),pointers+1,np.concatenate(ids).astype(int)+1,np.concatenate(d)]
 else:g=estimator.radius_neighbors_graph(query,radius=None if c['query_k']<0 else c['query_radius'],mode=c['mode'],sort_results=bool(c['sort']))
 return [np.array([*g.shape,g.nnz]),g.indptr+1,g.indices+1,g.data]

def request(c,x,q):
 m=0 if c['implicit'] else len(q)
 header=[c['model'],c['family'],len(x),x.shape[1],m,c['storage'],c['query_storage'],c['implicit'],c['fit_k'],c['query_k'],
  c['fit_radius'],c['query_radius'],c['metric'],c['power'],c['sort'],c['mode'],c['mutate'],c['outputs']]
 rows=list(x)+([] if c['implicit'] else list(q))
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 paths=[Path(__file__),ROOT/'src/sklearn_neighbors.f90',ROOT/'app/reference_supervised_neighbor_queries.f90',Path(base.__file__),Path(classification.__file__),Path(regression.__file__),Path(np._core._multiarray_umath.__file__),Path(pairwise_source.__file__),Path(validation_source.__file__),Path(csr_source.__file__),Path(compressed_source.__file__)]
 import sklearn.metrics._dist_metrics as metric_binary
 import sklearn.metrics._pairwise_distances_reduction._argkmin as argmin_binary
 import sklearn.metrics._pairwise_distances_reduction._radius_neighbors as radius_binary
 import sklearn.metrics._pairwise_distances_reduction._datasets_pair as dataset_binary
 import scipy.sparse._sparsetools as sparse_binary
 paths += [Path(v.__file__) for v in [metric_binary,argmin_binary,radius_binary,dataset_binary,sparse_binary]]
 paths+=list((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256();cases=[];failures=[];groups=0;rejected=0;warnings_count=0;native_rejections=[]
 for index,c in enumerate(fixtures()):
  x,q=case_data(c);wire=request(c,x,q);requests.update(wire.encode())
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:want=source(c,x,q)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:want=dict(error=type(error).__name__+': '+str(error))
   warnings_count+=len(caught)
  cases.append(dict(index=index,case=c,request=wire,want=want))
  if isinstance(want,list):
   for values in want:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 good=[v for v in cases if isinstance(v['want'],list)];bad=[v for v in cases if isinstance(v['want'],dict)]
 for offset in range(0,len(good),32):
  batch=good[offset:offset+32];run=subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),text=True,capture_output=True)
  lines=run.stdout.splitlines();at=0
  for v in batch:
   for field,want in enumerate(v['want']):
    if at>=len(lines):failures.append(dict(index=v['index'],case=v['case'],field=field,error='missing output',returncode=run.returncode,stderr=run.stderr[-1000:]));continue
    actual=np.fromstring(lines[at],sep=' ');at+=1;groups+=1;native.update(actual.tobytes())
    integer=field==0 or (v['case']['family']==0 and field==2) or (v['case']['family'] not in [0,2] and field in [1,2])
    same=actual.shape==want.shape and (np.array_equal(actual,want) if integer else np.allclose(actual,want,rtol=2e-12,atol=2e-12,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
  if run.returncode or at!=len(lines):failures.append(dict(batch=offset,error='batch execution or output framing',returncode=run.returncode,stderr=run.stderr[-1000:]))
 for v in bad:
  run=subprocess.run([str(args.executable)],input=v['request'],text=True,capture_output=True);out=run.stdout+run.stderr
  if run.returncode and 'fscikit-learn:' in out and not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):
   rejected+=1;native_rejections.append(dict(index=v['index'],returncode=run.returncode))
  else:failures.append(dict(index=v['index'],case=v['case'],field='rejection',returncode=run.returncode,output=out[-1500:]))
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.executable)==binary
 report=dict(status='passed' if not failures else 'failed',configurations=len(cases),accepted=len(good),matching_rejections=rejected,source_rejections=len(bad),groups=groups,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),accepted_indices=[v['index'] for v in good],rejected_cases=[dict(index=v['index'],case=v['case'],error=v['want']['error']) for v in bad],native_rejections=native_rejections,sklearn=sklearn.__version__,warnings=warnings_count,no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','accepted_indices','rejected_cases','native_rejections']})
 if failures:raise SystemExit(1)

if __name__=='__main__':main()
