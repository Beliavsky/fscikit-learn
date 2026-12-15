"""Strict raw supervised fitted queries/graphs against sklearn 1.6.1."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import scipy.sparse as sp
import sklearn
import neighbor_object_reference as objects
from sklearn.neighbors import NearestNeighbors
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

def original_fixtures():
 index=0
 for model,metric in itertools.product(range(5),objects.METRICS):
  families=[0,1,2] if model<2 else [3,4] if model<4 else list(range(5))
  algorithms=['auto','brute','kd_tree','ball_tree'] if model==4 else ['brute']
  for algorithm,family,query_storage,implicit,seed in itertools.product(algorithms,families,[0,1],[0,1],[0,42]):
   yield dict(model=model,family=family,n=9,p=2 if metric=='haversine' else 4,m=3,storage=0,query_storage=query_storage,implicit=implicit,
    fit_k=2,query_k=-1 if index%2==0 else 3,fit_radius=.8,query_radius=0. if index%5==0 else 2.,
    metric=metric,power=1.5 if metric=='minkowski' else 2.,sort=index%2,mode='distance' if index%3 else 'connectivity',
    mutate=(index//2)%2,outputs=1+(index//4)%2,seed=seed,algorithm=algorithm)
   index+=1
  for seed in [0,42]:
   yield dict(model=model,family=0 if model<2 or model==4 else 3,n=9,p=2 if metric=='haversine' else 4,m=3,
    storage=1,query_storage=1,implicit=0,fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric=metric,power=2.,sort=0,
    mode='distance',mutate=0,outputs=1,seed=seed,algorithm='brute')
  if model in [0,1,4]:
   for algorithm,query_storage,implicit,family in itertools.product(algorithms,[0,1],[0,1],[0,1,2]):
    yield dict(model=model,family=family,n=9,p=2 if metric=='haversine' else 4,m=3,
     storage=1,query_storage=query_storage,implicit=implicit,fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric=metric,power=2.,sort=0,
     mode='distance',mutate=1,outputs=2,seed=42,algorithm=algorithm)

def case_data(c):
 if c.get('block_boundary'):
  x=np.tile([1.,0.,1.,0.],(c['n'],1));x[-1]=1
  q=np.tile([1.,0.,0.,0.],(c['m'],1));q[-1]=[2,1,1,1]
  return x,q
 rng=np.random.RandomState(c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['seed']==42:x=(x>0).astype(float);q=(q>0).astype(float)
 x[1]=x[0];x[2]=0;q[0]=x[0]
 if c.get('defined_boundary'):x[-1]=1;q[-1]=1
 return x,q

def undefined_source_pairs(c,x,q):
 if c['metric']!='braycurtis' or not (c['storage'] or (c['query_storage'] and not c['implicit'])):return []
 left=x if c['implicit'] else q;ls=c['storage'] if c['implicit'] else c['query_storage'];rs=c['storage']
 def rows(a,sparse):
  indices=[np.flatnonzero(row) if sparse else np.arange(a.shape[1]) for row in a]
  starts=np.r_[0,np.cumsum([len(v) for v in indices])]
  return indices,starts,int(starts[-1])
 a,ap,an=rows(left,ls);b,bp,bn=rows(x,rs);undefined=[]
 for i,ia in enumerate(a):
  for j,ib in enumerate(b):
   ai=bi=0
   while ai<len(ia) and bi<len(ib):
    if ia[ai]==ib[bi]:ai+=1;bi+=1
    elif ia[ai]<ib[bi]:ai+=1
    else:bi+=1
   if ai==len(ia) and bi<len(ib):
    bad=(ap[i]+ai>=an) if ls else i+1>=len(left)
   elif ai<len(ia):bad=(bp[j]+bi>=bn) if rs else j+1>=len(x)
   else:bad=False
   if bad:undefined.append([i,j])
 return undefined

def fixtures():
 for c in original_fixtures():
  yield c
  x,q=case_data(c)
  if undefined_source_pairs(c,x,q):yield dict(c,defined_boundary=True)
 for algorithm,family,query_storage,implicit,seed in itertools.product(['auto','brute','kd_tree','ball_tree'],[0,3],[0,1],[0,1],[0,42]):
  yield dict(model=4,family=family,n=9,p=4,m=3,storage=0,query_storage=query_storage,implicit=implicit,
   fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric='minkowski',power=.5,sort=1,
   mode='distance',mutate=0,outputs=1,seed=seed,algorithm=algorithm)
 for storage in [0,1]:
  yield dict(model=4,family=0,n=1024,p=4,m=1025,storage=1,query_storage=storage,implicit=0,
   fit_k=2,query_k=2,fit_radius=1.,query_radius=1.,metric='braycurtis',power=2.,sort=0,
   mode='distance',mutate=0,outputs=1,seed=0,algorithm='brute',block_boundary=True)

def stored(x,precomputed):
 if precomputed:
  return sp.csr_matrix((x.ravel().copy(),np.tile(np.arange(x.shape[1]),len(x)),np.arange(len(x)+1)*x.shape[1]),shape=x.shape)
 return sp.csr_matrix(x)

def source(c,x,q):
 kinds=[KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor,NearestNeighbors]
 kwargs=dict(algorithm=c['algorithm'],metric=objects.metric(c['metric'],c['p'],c['power']),p=c['power'])
 kwargs.update(n_neighbors=c['fit_k']) if c['model']<2 or c['model']==4 else kwargs.update(radius=c['fit_radius'])
 if c['model']==4:kwargs.update(leaf_size=2,radius=c['fit_radius'])
 estimator=kinds[c['model']](**kwargs)
 targets=np.array([[((i+1)%3+3*j) if c['model']%2==0 else (2*(i+1)+j)/7 for j in range(1,c['outputs']+1)] for i in range(len(x))])
 train=stored(x,False) if c['storage'] else x
 if c['model']==4:estimator.fit(train)
 else:estimator.fit(train,targets[:,0] if c['outputs']==1 else targets)
 if c['mutate']:
  estimator.metric=objects.metric('euclidean',c['p']);estimator.p=-1
  if c['model']<2 or c['model']==4:estimator.n_neighbors=min(3,c['n']-1)
  else:estimator.radius=c['query_radius']
  if c['model']==4:estimator.radius=c['query_radius']
 query=None if c['implicit'] else stored(q,False) if c['query_storage'] else q
 if c['family']==0:
  d,ids=estimator.kneighbors(query,n_neighbors=None if c['query_k']<0 else c['query_k'])
  values=[np.array(d.shape),d.ravel(),ids.ravel()+1]
 elif c['family'] in [1,2]:
  g=estimator.kneighbors_graph(query,n_neighbors=None if c['query_k']<0 else c['query_k'],mode=c['mode'])
  values=[np.array(g.shape),g.toarray().ravel()] if c['family']==2 else [np.array([*g.shape,g.nnz]),g.indptr+1,g.indices+1,g.data]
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
  c['fit_radius'],c['query_radius'],c['metric'],c['power'],c['sort'],c['mode'],c['mutate'],c['outputs'],c['algorithm']]
 rows=list(x)+([] if c['implicit'] else list(q))
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 paths=[Path(__file__),Path(objects.__file__),ROOT/'src/sklearn_distance_metrics.f90',ROOT/'src/sklearn_neighbor_query.f90',ROOT/'src/sklearn_neighbor_tree.f90',ROOT/'src/sklearn_neighbor_ball_tree.f90',ROOT/'src/sklearn_neighbors.f90',ROOT/'app/reference_neighbor_object_queries.f90',Path(base.__file__),Path(classification.__file__),Path(regression.__file__),Path(np._core._multiarray_umath.__file__),Path(pairwise_source.__file__),Path(validation_source.__file__),Path(csr_source.__file__),Path(compressed_source.__file__)]
 import sklearn.metrics._dist_metrics as metric_binary
 import sklearn.metrics._pairwise_distances_reduction._argkmin as argmin_binary
 import sklearn.metrics._pairwise_distances_reduction._radius_neighbors as radius_binary
 import sklearn.metrics._pairwise_distances_reduction._datasets_pair as dataset_binary
 import scipy.sparse._sparsetools as sparse_binary
 paths += [Path(v.__file__) for v in [metric_binary,argmin_binary,radius_binary,dataset_binary,sparse_binary]]
 paths+=list((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256();cases=[];failures=[];undefined_cases=[];undefined_differences=[];groups=0;rejected=0;warnings_count=0;native_rejections=[]
 for index,c in enumerate(fixtures()):
  x,q=case_data(c);wire=request(c,x,q);requests.update(wire.encode())
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:want=source(c,x,q)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:want=dict(error=objects.error_text(error))
   warnings_count+=len(caught)
  undefined=undefined_source_pairs(c,x,q)
  if undefined and isinstance(want,list):undefined_cases.append(dict(index=index,case=c,pairs=undefined,raw_source=[v.tolist() for v in want]))
  cases.append(dict(index=index,case=c,request=wire,want=want,undefined=bool(undefined)))
  if isinstance(want,list) and not undefined:
   for values in want:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 good=[v for v in cases if isinstance(v['want'],list)];bad=[v for v in cases if isinstance(v['want'],dict)]
 for offset in range(0,len(good),32):
  batch=good[offset:offset+32];run=subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),text=True,capture_output=True)
  lines=run.stdout.splitlines();at=0
  for v in batch:
   for field,want in enumerate(v['want']):
    if at>=len(lines):failures.append(dict(index=v['index'],case=v['case'],field=field,error='missing output',returncode=run.returncode,stderr=run.stderr[-1000:]));continue
    actual=np.fromstring(lines[at],sep=' ');at+=1;groups+=1;native.update(actual.tobytes())
    integer=field==len(v['want'])-1 or field==0 or (v['case']['family']==0 and field==2) or (v['case']['family'] not in [0,2] and field in [1,2])
    same=actual.shape==want.shape and (np.array_equal(actual,want) if integer else np.allclose(actual,want,rtol=2e-12,atol=2e-12,equal_nan=True))
    if not same:(undefined_differences if v['undefined'] and actual.shape==want.shape else failures).append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
    if v['undefined'] and v['case']['family']==0 and field==2 and actual.shape==want.shape:
     rows=v['case']['n'] if v['case']['implicit'] else v['case']['m'];ids=actual.reshape(rows,-1)
     if not (np.all(ids>=1) and np.all(ids<=v['case']['n']) and all(len(np.unique(row))==len(row) for row in ids)):
      failures.append(dict(index=v['index'],field=field,error='invalid or repeated bounded-fallback neighbors'))
  if run.returncode or at!=len(lines):failures.append(dict(batch=offset,error='batch execution or output framing',returncode=run.returncode,stderr=run.stderr[-1000:]))
 for v in bad:
  run=subprocess.run([str(args.executable)],input=v['request'],text=True,capture_output=True);out=run.stdout+run.stderr
  if run.returncode and 'fscikit-learn:' in out and not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):
   rejected+=1;native_rejections.append(dict(index=v['index'],returncode=run.returncode))
  else:failures.append(dict(index=v['index'],case=v['case'],field='rejection',returncode=run.returncode,output=out[-1500:]))
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.executable)==binary
 report=dict(status=('passed_with_limits' if undefined_cases else 'passed') if not failures else 'failed',strict_parity=not failures and not undefined_cases,reference_hash_scope='defined-source cases',undefined_source_cases=undefined_cases,undefined_source_differences=undefined_differences,configurations=len(cases),accepted=len(good),matching_rejections=rejected,source_rejections=len(bad),groups=groups,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),accepted_indices=[v['index'] for v in good],rejected_cases=[dict(index=v['index'],case=v['case'],error=v['want']['error']) for v in bad],native_rejections=native_rejections,sklearn=sklearn.__version__,warnings=warnings_count,no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','accepted_indices','rejected_cases','native_rejections','undefined_source_cases','undefined_source_differences']})
 if failures:raise SystemExit(1)

if __name__=='__main__':main()
