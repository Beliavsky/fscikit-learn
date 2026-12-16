"""Callable metrics against sklearn 1.6.1 agglomerative estimators."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,importlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering,FeatureAgglomeration
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 rng=np.random.RandomState(2515)
 for n,p in [(9,5),(17,7)]:
  original=rng.normal(size=(n,p))
  for conn,variant,linkage,feature,full,threshold in itertools.product(range(6),range(6),['single','complete','average'],[False,True],['auto','false'],[-1.,.5]):
   if variant>=4 and conn:continue
   x=original.copy()
   if variant==3:x=np.rint(x)
   objects=p if feature else n;k=0 if threshold>=0 else max(1,objects//2)
   case=dict(n=n,p=p,conn=conn,variant=variant,linkage=linkage,feature=feature,full=full,threshold=threshold,k=k)
   text=f'{n} {p} {int(feature)} {conn} {variant} {linkage} {full} {k} {threshold}\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'
   yield case,x,text

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._agglomerative','sklearn.cluster._feature_agglomeration','sklearn.cluster._hierarchical_fast','scipy.cluster.hierarchy','numpy._core._multiarray_umath','sklearn.metrics.pairwise','sklearn.utils.graph','sklearn.utils.validation','scipy.sparse.csgraph._min_spanning_tree']]}
 records=[];accepted=[];payloads=[]
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2);pending=[]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for case,x,text in fixtures():
   rec=dict(case=case,differences=[]);records.append(rec);counts=[0,0]
   def calculate(a,b):
    v=0.
    for j in range(len(a)):
     if case['variant']==0:v=v+(j+1)*(a[j]-b[j])**2
     else:v=v+(j+1)*abs(a[j]-b[j])
    if case['variant']==0:v=np.sqrt(v)
    if case['variant']==1:v=v+2+.03*a[0]-.02*b[0]
    if case['variant']==2:v=v-3
    return v
   def metric(*args):
    if len(args)==2:
     counts[1]+=1;return calculate(*args)
    counts[0]+=1;data=args[0];n=len(data)
    d=np.full((n,n+2) if case['variant']==5 else (n,n),np.nan)
    for i in range(n):
     for j in range(n):
      if case['variant']>=4 and j<=i:continue
      d[i,j]=calculate(data[i],data[j])
    return d
   objects=x.shape[1] if case['feature'] else len(x);g=np.zeros((objects,objects))
   for i in range(objects-1):
    if case['conn']==3 and i+1==objects//2:continue
    if case['conn']!=5:g[i,i+1]=1
   connectivity=None
   if case['conn']==1:connectivity=g
   elif case['conn']==2:connectivity=g.astype(bool)
   elif case['conn'] in [3,5]:connectivity=csr_matrix(g)
   elif case['conn']==4:connectivity=lambda data:csr_matrix(g)
   kw=dict(n_clusters=case['k'] or None,linkage=case['linkage'],metric=metric,connectivity=connectivity,compute_full_tree={'auto':'auto','false':False}[case['full']],compute_distances=True,distance_threshold=None if case['threshold']<0 else case['threshold'])
   try:model=(FeatureAgglomeration if case['feature'] else AgglomerativeClustering)(**kw).fit(x)
   except (ValueError,TypeError,IndexError) as error:
    rec['source_error']=dict(type=type(error).__name__,message=str(error));pending.append((rec,pool.submit(subprocess.run,[str(a.executable)],input=text,text=True,capture_output=True)));continue
   full=not case['conn'] or case['full']=='auto' and (case['threshold']>=0 or case['k']<max(100,.02*objects))
   meta=[model.n_features_in_,model.n_leaves_,model.n_connected_components_,model.n_clusters_,int(full),int(model.n_connected_components_>1)]+counts
   z=model.transform(x) if case['feature'] else np.empty(0);back=model.inverse_transform(z) if case['feature'] else np.empty(0)
   rec['source']=[model.labels_.tolist(),model.children_.ravel().tolist(),model.distances_.tolist(),meta,z.ravel().tolist(),back.ravel().tolist()];accepted.append(rec);payloads.append(text)
   if len(records)%128==0:print('Prepared callable metric cases',len(records),flush=True)
 for rec,future in pending:
  run=future.result();out=run.stdout+run.stderr
  if not run.returncode or 'fscikit-learn:' not in out or any(t in out for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):rec['differences'].append('rejection mismatch');rec['native_output']=out
 pool.shutdown();payload=''.join(payloads);run=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True);lines=run.stdout.splitlines()
 for i,rec in enumerate(accepted):
  chunk=lines[6*i:6*i+6]
  if len(chunk)!=6:rec['differences'].append('missing output');continue
  for j,(line,want) in enumerate(zip(chunk,rec['source'])):
   got=np.fromstring(line,sep=' ')
   try:
    if j in [0,1,3]:np.testing.assert_array_equal(got,want)
    else:np.testing.assert_allclose(got,want,atol=3e-10,rtol=3e-10)
   except AssertionError:rec['differences'].append(j);rec.setdefault('native',{})[j]=got.tolist()
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.with_suffix('.stderr').write_text(run.stderr)
 assert all(sha(p)==h for p,h in sources.items())
 report=dict(status='passed' if not run.returncode and not any(r['differences'] for r in records) else 'failed',configurations=len(records),accepted=len(accepted),matching_rejections=sum('source_error' in r and not r['differences'] for r in records),groups=6*len(accepted),native_returncode=run.returncode,failures=[i for i,r in enumerate(records) if r['differences']],source_sha256=sources,inputs={str(Path(__file__)):sha(__file__),str(a.executable):sha(a.executable)},input_sha256=hashlib.sha256(payload.encode()).hexdigest(),records=records)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['records','inputs','source_sha256','failures']},flush=True)
 assert report['status']=='passed',report['failures'][:20]
if __name__=='__main__':main()
