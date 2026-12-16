"""MeanShift constructor seeds, composed predictions and typed searches."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from sklearn.cluster import MeanShift
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(model,x,y=None):
 if isinstance(model,Pipeline):model=model[-1]
 return -float(len(model.cluster_centers_))
def fixtures():
 rng=np.random.RandomState(5116)
 for n,p,m in [(24,2,5),(21,1,4)]:
  x=rng.normal(scale=.12,size=(n,p));x[:,0]+=np.repeat([-3.,0.,3.],n//3);rng.shuffle(x)
  q=np.vstack([x[:m-2]+.017,np.full((1,p),-20.),np.full((1,p),20.)])
  for family,seedmode,bw,bins,all_points,iters in itertools.product([0,1],range(8),[.75,-1.],[0,1],[0,1],[0,1,20]):
   data=StandardScaler(with_mean=False).fit_transform(x) if family else x
   seeds=None
   if seedmode==1:seeds=data[[0,-1]].copy()
   elif seedmode==2:seeds=np.vstack([np.mean(data[x[:,0]<-1],axis=0),np.mean(data[abs(x[:,0])<1],axis=0),np.mean(data[x[:,0]>1],axis=0)])
   elif seedmode==3:seeds=data[[0,0,-1]].copy()
   elif seedmode==4:seeds=np.full((2,p),100.)
   elif seedmode==5:seeds=np.zeros((2,p+1))
   elif seedmode==6:seeds=np.empty((0,p))
   elif seedmode==7:seeds=data[:2].copy();seeds[0,0]=np.nan
   yield dict(n=n,p=p,m=m,family=family,seedmode=seedmode,bw=bw,bins=bins,all_points=all_points,iters=iters,freq=1),x,q,seeds
  for family,all_points in itertools.product([2,3],[0,1]):
   data=StandardScaler(with_mean=False).fit_transform(x) if family==3 else x
   seeds=np.vstack([np.mean(data[x[:,0]<-1],axis=0),np.mean(data[abs(x[:,0])<1],axis=0),np.mean(data[x[:,0]>1],axis=0)])
   yield dict(n=n,p=p,m=m,family=family,seedmode=2,bw=.75,bins=1,all_points=all_points,iters=20,freq=1),x,q,seeds
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n)for n in ['sklearn.cluster._mean_shift','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.pipeline','sklearn.model_selection._search','sklearn.model_selection._split','sklearn.base','sklearn.preprocessing._data','numpy._core._multiarray_umath']]}
 records=[];accepted=[];payload=[];pending=[]
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for case,x,q,seeds in fixtures():
   ns=-1 if seeds is None else len(seeds);sp=x.shape[1] if seeds is None else seeds.shape[1]
   wire=f"{case['n']} {case['p']} {case['m']} {case['family']} {ns} {sp} {case['bw']} {case['bins']} {case['freq']} {case['all_points']} {case['iters']}\n"+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in np.vstack([x,q]))+'\n'
   if seeds is not None:wire+='\n'.join(' '.join(format(v,'.17g')for v in row)for row in seeds)+('\n' if len(seeds) else '')
   rec=dict(case=case,differences=[]);records.append(rec)
   base=MeanShift(bandwidth=None if case['bw']==-1 else case['bw'],seeds=seeds,bin_seeding=bool(case['bins']),min_bin_freq=case['freq'],cluster_all=bool(case['all_points']),max_iter=case['iters'])
   model=Pipeline([('scale',StandardScaler(with_mean=False)),('mean',base)]) if case['family'] in [1,3] else base
   try:
    if case['family']>=2:
     prefix='mean__' if case['family']==3 else '';grid={prefix+'bandwidth':[.75,None],prefix+'seeds':[None,seeds]}
     kw=dict(estimator=model,cv=3,scoring=score,error_score='raise')
     search=RandomizedSearchCV(param_distributions=grid,n_iter=3,random_state=42,**kw) if case['family']==3 else GridSearchCV(param_grid=grid,**kw)
     search.fit(x);model=search.best_estimator_;train=search.predict(x);query=search.predict(q);labels=train
     extra=[search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]]
    else:labels=model.fit_predict(x);train=model.predict(x);query=model.predict(q);extra=[[],[],[]]
    fitted=model[-1] if isinstance(model,Pipeline) else model
    rec['source']=[fitted.cluster_centers_.ravel().tolist(),labels.tolist(),train.tolist(),query.tolist(),[int(fitted.n_features_in_),int(fitted.n_iter_),len(fitted.cluster_centers_)]]+extra
    accepted.append(rec);payload.append(wire)
   except (ValueError,TypeError,IndexError)as e:
    rec['source_error']=dict(type=type(e).__name__,message=str(e));pending.append((rec,pool.submit(subprocess.run,[str(a.executable)],input=wire,text=True,capture_output=True)))
   if len(records)%128==0:print('Prepared MeanShift constructor cases',len(records),flush=True)
 for rec,future in pending:
  run=future.result();out=run.stdout+run.stderr
  if not run.returncode or 'fscikit-learn:' not in out or any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):rec['differences'].append('rejection');rec['native_output']=out
 pool.shutdown();wire=''.join(payload);run=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True);lines=run.stdout.splitlines()
 for i,rec in enumerate(accepted):
  chunk=lines[i*8:i*8+8]
  if len(chunk)!=8:rec['differences'].append('framing');continue
  for field,(line,want)in enumerate(zip(chunk,rec['source'])):
   got=np.fromstring(line,sep=' ')
   try:
    if field in [1,2,3,4,6]:np.testing.assert_array_equal(got,want)
    else:np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12)
   except AssertionError:rec['differences'].append(field);rec.setdefault('native',{})[field]=got.tolist()
 assert all(sha(p)==h for p,h in sources.items())
 report=dict(status='passed' if not run.returncode and not any(r['differences']for r in records)and len(lines)==8*len(accepted)else'failed',configurations=len(records),accepted=len(accepted),matching_rejections=sum('source_error'in r and not r['differences']for r in records),groups=8*len(accepted),native_returncode=run.returncode,stderr=run.stderr,failures=[i for i,r in enumerate(records)if r['differences']],records=records,inputs={str(Path(__file__)):sha(__file__),str(a.executable):sha(a.executable)},source_sha256=sources,input_sha256=hashlib.sha256(wire.encode()).hexdigest())
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items()if k not in ['records','inputs','source_sha256','stderr','failures']},flush=True);assert report['status']=='passed',report['failures'][:20]
if __name__=='__main__':main()
