"""Raw sklearn 1.6.1 OPTICS estimator/graph metric and backend comparisons."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,importlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.cluster import OPTICS,compute_optics_graph
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def callback(x,y):return np.sqrt(np.sum((x-y)**2))

def fixtures():
 rng=np.random.RandomState(714)
 for n,p,k in [(9,2,3),(23,4,3),(31,17,7)]:
  x=rng.normal(size=(n,p));x[rng.random_sample(x.shape)<.35]=0;x[-1]=x[0]
  for variant,alg,storage,radius,method in itertools.product([0,1,2,3,4,5,6,7,8,9,11,12,13,14,15],['auto','brute','kd_tree','ball_tree'],range(2),[0.,1.5,np.inf],['xi','dbscan']):
   # Callable backend extension is dense; CSR functional callbacks remain outside this API.
   if variant==11 and storage:continue
   metric={0:'euclidean',1:'minkowski',2:'seuclidean',3:'mahalanobis',4:'minkowski',5:'cosine',6:'canberra',7:'hamming',8:'mahalanobis',9:'pyfunc',11:'euclidean',12:'minkowski',13:'minkowski',14:'minkowski',15:'minkowski'}[variant]
   params={}
   if variant==1:params=dict(p=3.,w=np.arange(1,p+1)/p)
   if variant==2:params=dict(V=np.arange(1,p+1,dtype=float))
   if variant==3:params=dict(VI=np.diag(1/np.arange(1,p+1)))
   if variant==4:params=dict(p=1.)
   if variant==8:params=dict(V=np.diag(np.arange(1,p+1,dtype=float)))
   if variant==14:params=dict(p=.5)
   if variant==15:params=dict(p=np.inf)
   power={12:.5,13:np.inf}.get(variant,2.)
   case=dict(n=n,p=p,k=k,variant=variant,algorithm=alg,storage=storage,radius=str(radius),method=method,metric=metric)
   kw=dict(min_samples=k,max_eps=radius,metric=metric,p=power,metric_params=params or None,algorithm=alg,leaf_size=3)
   text=f'{n} {p} {storage} {variant} {metric} {alg} {radius} {power} {k} 3 {method}\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
   yield case,kw,csr_matrix(x) if storage else x.copy(),text
 # Nonzero diagonal and asymmetric precomputed inputs are valid sklearn distances.
 for n in [3,13]:
  x=np.abs(rng.normal(size=(n,n)))+.01
  for alg,storage,radius,method in itertools.product(['auto','brute','kd_tree','ball_tree'],range(2),[0.,.3,np.inf],['xi','dbscan']):
   case=dict(n=n,p=n,k=2,variant=10,algorithm=alg,storage=storage,radius=str(radius),method=method,metric='precomputed')
   kw=dict(min_samples=2,max_eps=radius,metric='precomputed',p=2.,metric_params=None,algorithm=alg,leaf_size=3)
   text=f'{n} {n} {storage} 10 precomputed {alg} {radius} 2 2 3 {method}\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
   yield case,kw,csr_matrix(x) if storage else x.copy(),text


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._optics','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.metrics._dist_metrics','scipy.spatial.distance','scipy.spatial._distance_wrap','scipy.spatial._distance_pybind','sklearn.neighbors._kd_tree','sklearn.neighbors._ball_tree','sklearn.metrics._pairwise_distances_reduction._argkmin','sklearn.metrics._pairwise_distances_reduction._radius_neighbors','numpy._core._multiarray_umath']]}
 records=[];accepted=[];payloads=[]
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  for case,kw,x,text in fixtures():
   record=dict(case=case,differences=[]);records.append(record)
   try:
    model=OPTICS(cluster_method=case['method'],**kw).fit(x)
    graphkw=dict(kw,n_jobs=1)
    if case['variant']==11:graphkw.update(metric=callback,metric_params=None)
    graph=compute_optics_graph(x,**graphkw)
   except (ValueError,TypeError) as error:
    record['source_error']=dict(type=type(error).__name__,message=str(error))
    run=subprocess.run([str(a.executable)],input=text,text=True,capture_output=True)
    output=run.stdout+run.stderr
    record['native_returncode']=run.returncode
    if not run.returncode or 'fscikit-learn:' not in output or any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):record['differences'].append('rejection mismatch');record['native_output']=output
    continue
   pred=lambda a:np.where(a<0,-1,a+1)
   record['source']=[model.ordering_+1,model.core_distances_,model.reachability_,pred(model.predecessor_),model.labels_,model.cluster_hierarchy_+1 if case['method']=='xi' else [],graph[0]+1,graph[1],graph[2],pred(graph[3])]
   record['source']=[np.asarray(v).ravel().tolist() for v in record['source']]
   accepted.append(record);payloads.append(text)
 payload=''.join(payloads)
 run=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True)
 lines=run.stdout.splitlines()
 for i,record in enumerate(accepted):
  chunk=lines[10*i:10*i+10]
  if len(chunk)!=10:record['differences'].append('missing output');continue
  for j,(line,want) in enumerate(zip(chunk,record['source'])):
   got=np.fromstring(line,sep=' ')
   try:
    if j in [1,2,7,8]:np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12,equal_nan=True)
    else:np.testing.assert_array_equal(got,want)
   except AssertionError:record['differences'].append(j);record.setdefault('native',{})[j]=got.tolist()
 a.report.parent.mkdir(parents=True,exist_ok=True)
 a.report.with_suffix('.stderr').write_text(run.stderr)
 assert all(sha(p)==h for p,h in sources.items())
 result=dict(source_sha256=sources,status='passed' if not run.returncode and not any(r['differences'] for r in records) else 'failed',configurations=len(records),accepted=len(accepted),matching_rejections=sum('source_error' in r and not r['differences'] for r in records),failed_configurations=sum(bool(r['differences']) for r in records),native_returncode=run.returncode,groups=10*len(accepted),sklearn=sklearn.__version__,scipy=scipy.__version__,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),inputs={str(Path(__file__)):sha(__file__),str(a.executable):sha(a.executable)},records=records)
 a.report.write_text(json.dumps(result,indent=2)+'\n')
 print({k:v for k,v in result.items() if k not in ['records','inputs','source_sha256']},flush=True)
 assert result['status']=='passed'

if __name__=='__main__':main()
