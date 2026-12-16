"""BIRCH fitted global estimators, stream updates and constructor cloning."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator,ClusterMixin,clone
from sklearn.cluster import Birch,AgglomerativeClustering,KMeans,DBSCAN,OPTICS,HDBSCAN,MeanShift,AffinityPropagation,SpectralClustering,MiniBatchKMeans,BisectingKMeans
from sklearn.mixture import GaussianMixture,BayesianGaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Spy(ClusterMixin,BaseEstimator):
 def __init__(self,offset=7):self.offset=offset;self.calls=0
 def fit_predict(self,x,y=None):
  self.calls+=1;self.last_x=x.copy();return self.offset+self.calls+np.arange(len(x))%3
def global_model(family):
 km=lambda:KMeans(n_clusters=2,n_init=1,random_state=42,max_iter=30)
 return {1:lambda:AgglomerativeClustering(n_clusters=2,linkage='average'),2:km,3:lambda:DBSCAN(eps=1.4,min_samples=2),4:lambda:OPTICS(min_samples=2,min_cluster_size=2,cluster_method='dbscan',eps=1.4),5:lambda:HDBSCAN(min_samples=2,min_cluster_size=2),6:lambda:MeanShift(bandwidth=1.4,max_iter=30),7:lambda:AffinityPropagation(preference=-5,damping=.7,max_iter=50,convergence_iter=10,random_state=42),8:lambda:SpectralClustering(n_clusters=2,n_init=1,random_state=42,gamma=.4,assign_labels='cluster_qr',eigen_solver='arpack',eigen_tol=0),9:lambda:MiniBatchKMeans(n_clusters=2,n_init=1,random_state=42,max_iter=3,batch_size=7),10:lambda:BisectingKMeans(n_clusters=2,n_init=1,random_state=42,max_iter=30),11:lambda:Birch(threshold=.25,branching_factor=3,n_clusters=None),12:lambda:Pipeline([('scale',StandardScaler(with_mean=False)),('km',km())]),13:lambda:GaussianMixture(n_components=2,covariance_type='diag',init_params='random',random_state=42,max_iter=10),14:lambda:BayesianGaussianMixture(n_components=2,covariance_type='diag',init_params='random',random_state=42,max_iter=10),15:Spy}[family]()
def canonical(values,sub):
 mapping={};result=[]
 for v in sub:
  if int(v)!=-1 and int(v) not in mapping:mapping[int(v)]=len(mapping)
 for v in values:result.append(-1 if int(v)==-1 else mapping[int(v)])
 return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.cluster._birch','sklearn.cluster._agglomerative','sklearn.cluster._kmeans','sklearn.cluster._bisect_k_means','sklearn.cluster._dbscan','sklearn.cluster._optics','sklearn.cluster._hdbscan.hdbscan','sklearn.cluster._mean_shift','sklearn.cluster._affinity_propagation','sklearn.cluster._spectral','sklearn.mixture._gaussian_mixture','sklearn.mixture._bayesian_mixture','sklearn.pipeline','sklearn.base']
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n)for n in modules]}
 cases=[];accepted=[];payload=[];rejections=[];rng=np.random.RandomState(4115)
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for n,p,m in [(18,3,4),(26,4,5)]:
   x=rng.normal(scale=.4,size=(n,p));x[:,0]+=np.repeat([-3.,3.],n//2);q=rng.normal(size=(m,p));q[:,0]+=np.where(np.arange(m)%2,3.,-3.)
   for family,mode,sparse,compute in itertools.product(range(1,16),range(4),range(2),range(2)):
    case=dict(n=n,p=p,m=m,family=family,mode=mode,sparse=sparse,compute_labels=compute);rec=dict(case=case,differences=[]);cases.append(rec)
    wire=f'{n} {p} {m} {family} {mode} {sparse} {compute} .05\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in np.vstack([x,q]))+'\n'
    a=csr_matrix(x) if sparse else x;b=csr_matrix(q) if sparse else q;model=Birch(threshold=.05,branching_factor=3,n_clusters=global_model(family),compute_labels=bool(compute))
    try:
     if mode in [0,3]:model.fit(a)
     else:
      cut=n//2;model.partial_fit(a[:cut]);model.partial_fit(a[cut:])
      if mode==2:model.partial_fit()
     if mode==3:model=clone(model);model.partial_fit(a[-3:])
     prediction=model.predict(b);distance=model.transform(b);labels=getattr(model,'labels_',np.empty(0,dtype=int));calls=model.n_clusters.calls if family==15 else 0
     last=model.n_clusters.last_x.ravel().tolist() if family==15 else []
     rec['source']=[model.subcluster_centers_.ravel().tolist(),model.subcluster_labels_.tolist(),labels.tolist(),prediction.tolist(),distance.ravel().tolist(),[model.n_features_in_,len(model.subcluster_centers_),len(labels),calls,0],last]
     accepted.append(rec);payload.append(wire)
    except (ValueError,TypeError,IndexError)as error:
     rec['source_error']=dict(type=type(error).__name__,message=str(error));rejections.append((rec,pool.submit(subprocess.run,[str(args.executable)],input=wire,text=True,capture_output=True)))
    if len(cases)%64==0:print('Prepared global estimator cases',len(cases),flush=True)
 for rec,future in rejections:
  run=future.result();output=run.stdout+run.stderr
  if not run.returncode or 'fscikit-learn:' not in output or any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):rec['differences'].append('rejection');rec['native_output']=output
 pool.shutdown();wire=''.join(payload);run=subprocess.run([str(args.executable)],input=wire,text=True,capture_output=True);lines=run.stdout.splitlines()
 for i,rec in enumerate(accepted):
  chunk=lines[7*i:7*i+7]
  if len(chunk)!=7:rec['differences'].append('framing');continue
  actual=[np.fromstring(line,sep=' ').tolist()for line in chunk];source=rec['source']
  for field,(got,want)in enumerate(zip(actual,source)):
   try:
    if field in [1,2,3]:
     if rec['case']['family']!=15:got=canonical(got,actual[1]);want=canonical(want,source[1])
     np.testing.assert_array_equal(got,want)
    elif field==5:np.testing.assert_array_equal(got,want)
    else:np.testing.assert_allclose(got,want,rtol=3e-10,atol=2e-7 if field==4 else 3e-12)
   except (AssertionError,KeyError):rec['differences'].append(field);rec.setdefault('native',{})[field]=actual[field]
 assert all(sha(p)==h for p,h in sources.items())
 report=dict(status='passed' if not run.returncode and not any(r['differences']for r in cases) and len(lines)==7*len(accepted) else 'failed',configurations=len(cases),accepted=len(accepted),matching_rejections=sum('source_error'in r and not r['differences']for r in cases),groups=7*len(accepted),native_returncode=run.returncode,stderr=run.stderr,failures=[i for i,r in enumerate(cases)if r['differences']],records=cases,inputs={str(Path(__file__)):sha(__file__),str(args.executable):sha(args.executable)},source_sha256=sources,input_sha256=hashlib.sha256(wire.encode()).hexdigest(),label_comparison='Partitions with -1 retained for native estimators; exact labels for custom stateful estimator')
 args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items()if k not in ['records','inputs','source_sha256','stderr','failures']},flush=True);assert report['status']=='passed',report['failures'][:20]
if __name__=='__main__':main()
