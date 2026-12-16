"""Raw sklearn HDBSCAN brute metric/hierarchy/medoid comparisons."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,math,importlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.cluster import HDBSCAN
from sklearn.metrics import pairwise_distances
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def euclidean(a,b):
 if hasattr(a,'toarray'):a=a.toarray().ravel()
 if hasattr(b,'toarray'):b=b.toarray().ravel()
 t=0.
 for x,y in zip(a,b):d=float(x)-float(y);t+=d*d
 return math.sqrt(t)
def positive(a,b):return 1.+euclidean(a,b)

def fixtures():
 rng=np.random.RandomState(1015)
 specs=[('euclidean',0),('minkowski',1),('seuclidean',2),('mahalanobis',3),('minkowski',4),('euclidean',5),('euclidean',6),('canberra',0),('braycurtis',0),('hamming',0),('jaccard',0),('dice',0),('rogerstanimoto',0),('russellrao',0),('sokalmichener',0),('sokalsneath',0),('yule',0),('correlation',0),('matching',0),('haversine',0)]
 for n,p in [(18,2),(27,5)]:
  x=rng.normal(scale=.2,size=(n,p))+np.repeat([-2.,0.,3.],n//3)[:,None];x[-1]=x[0]
  x[rng.random_sample(x.shape)<.2]=0
  for (metric,variant),storage,k,method,centers in itertools.product(specs,range(2),[1,3],['eom','leaf'],['none','both']):
   # sklearn 1.6.1 cannot compute feature centers from CSR. Its native correction has a separate retained suite.
   if storage and centers!='none':continue
   params={}
   if variant==1:params=dict(p=3.,w=np.arange(1,p+1)/(p+1))
   if variant==2:params=dict(V=np.arange(1,p+1,dtype=float))
   if variant==3:params=dict(VI=np.diag(1/np.arange(1,p+1)))
   if variant==4:params=dict(p=.5)
   func={5:euclidean,6:positive}.get(variant,metric)
   case=dict(n=n,p=p,storage=storage,variant=variant,metric=metric,k=k,method=method,centers=centers)
   kw=dict(min_cluster_size=3,min_samples=k,metric=func,metric_params=params or None,algorithm='brute',alpha=.8,cluster_selection_method=method,store_centers=None if centers=='none' else centers,copy=True)
   text=f'{n} {p} {storage} {variant} {metric} 3 {k} .8 {method} {centers}\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
   yield case,kw,csr_matrix(x) if storage else x.copy(),text

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._hdbscan.hdbscan','sklearn.cluster._hdbscan._tree','sklearn.metrics.pairwise','scipy.spatial._distance_pybind','numpy._core._multiarray_umath']]}
 records=[];accepted=[];texts=[]
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2);pending=[]
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  for case,kw,x,text in fixtures():
   rec=dict(case=case,differences=[]);records.append(rec)
   if len(records)%64==0:print('Prepared HDBSCAN metric cases',len(records),flush=True)
   try:
    model=HDBSCAN(**kw).fit(x)
   except (ValueError,TypeError,ZeroDivisionError) as error:
    rec['source_error']=dict(type=type(error).__name__,message=str(error));pending.append((rec,pool.submit(subprocess.run,[str(a.executable)],input=text,text=True,capture_output=True)));continue
   d=pairwise_distances(x,metric=kw['metric'],**(kw['metric_params'] or {}))/.8
   core=np.partition(d,case['k']-1,axis=1)[:,case['k']-1]
   tree=model._single_linkage_tree_
   children=np.column_stack([tree['left_node']+1,tree['right_node']+1]).ravel()
   rec['source']=[model.labels_.tolist(),model.probabilities_.tolist(),children.tolist(),tree['value'].tolist(),tree['cluster_size'].tolist(),core.tolist(),getattr(model,'centroids_',np.empty(0)).ravel().tolist(),getattr(model,'medoids_',np.empty(0)).ravel().tolist()]
   accepted.append(rec);texts.append(text)
 for rec,future in pending:
  run=future.result();out=run.stdout+run.stderr
  if not run.returncode or 'fscikit-learn:' not in out or any(t in out for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):rec['differences'].append('rejection mismatch');rec['native_output']=out
 pool.shutdown()
 payload=''.join(texts);run=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True);lines=run.stdout.splitlines()
 for i,rec in enumerate(accepted):
  chunk=lines[8*i:8*i+8]
  if len(chunk)!=8:rec['differences'].append('missing output');continue
  for j,(line,want) in enumerate(zip(chunk,rec['source'])):
   got=np.fromstring(line,sep=' ')
   try:
    if j in [0,2,4]:np.testing.assert_array_equal(got,want)
    else:np.testing.assert_allclose(got,want,rtol=3e-10,atol=3e-10,equal_nan=True)
   except AssertionError:rec['differences'].append(j);rec.setdefault('native',{})[j]=got.tolist()
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.with_suffix('.stderr').write_text(run.stderr)
 assert all(sha(p)==h for p,h in sources.items())
 result=dict(status='passed' if not run.returncode and not any(r['differences'] for r in records) else 'failed',configurations=len(records),accepted=len(accepted),matching_rejections=sum('source_error' in r and not r['differences'] for r in records),groups=8*len(accepted),native_returncode=run.returncode,failures=[i for i,r in enumerate(records) if r['differences']],input_sha256=hashlib.sha256(payload.encode()).hexdigest(),source_sha256=sources,inputs={str(Path(__file__)):sha(__file__),str(a.executable):sha(a.executable)},records=records)
 a.report.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['records','inputs','source_sha256','failures']},flush=True)
 assert result['status']=='passed',result['failures'][:25]
if __name__=='__main__':main()
