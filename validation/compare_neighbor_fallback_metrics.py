"""Raw fallback metrics including constant, partially missing and all-missing rows."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import sklearn
import scipy
import scipy.spatial.distance as scipy_distance
import scipy.spatial._distance_pybind as scipy_distance_pybind
import scipy.spatial._distance_wrap as scipy_distance_wrap
import sklearn.metrics.pairwise as pairwise_source
import sklearn.utils.extmath as extmath_source
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor
import sklearn.neighbors._base as base
import sklearn.neighbors._classification as classification
import sklearn.neighbors._regression as regression
import sklearn.metrics._classification as classifier_metrics
import sklearn.metrics._regression as regressor_metrics
ROOT=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METRICS=['correlation','yule','nan_euclidean']

def fixtures():
 for model,metric,scenario,seed,weights,outputs,implicit,selector in itertools.product(range(4),METRICS,
   ['signed','binary','zeros','constant','missing','all_missing'],[0,42],['uniform','distance'],[1,2],[0,1],[0,1]):
  yield dict(model=model,metric=metric,scenario=scenario,seed=seed,weights=weights,outputs=outputs,implicit=implicit,
   n=9,p=2 if metric=='haversine' else 4,m=3,k=1 if selector==0 else 3,radius=.3 if selector==0 else 3.)

def matrices(c):
 rng=np.random.RandomState(913+c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['scenario']=='binary':x=(x>0).astype(float);q=(q>0).astype(float)
 if c['scenario']=='zeros':x[:3]=0;q[1]=0
 x[1]=x[0];q[0]=x[0]
 if c['scenario']=='constant':x[:3]=2.;q[1]=-1.
 if c['scenario']=='missing':
  x[0,0]=np.nan;x[1,-1]=np.nan;q[0]=x[0];q[1,1]=np.nan
 if c['scenario']=='all_missing':x[0]=np.nan;q[1]=np.nan
 i=np.arange(1,c['n']+1)[:,None];j=np.arange(1,c['outputs']+1)[None,:]
 yr=np.sin(i+2*j)+.1*i;yc=6*((i+j)%3)-4
 m=c['n'] if c['implicit'] else c['m'];at=np.arange(1,m+1)[:,None]
 tr=.2*at-.1*j;tc=6*((at+j)%3)-4
 if c['outputs']>1:yc=(i+j)%2;tc=(at+j)%2
 return x,q,yr,yc,tr,tc

def source(c,data):
 x,q,yr,yc,tr,tc=data;kinds=[KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor]
 kwargs=dict(algorithm='brute',metric=c['metric'],weights=c['weights'])
 if c['model']<2:kwargs['n_neighbors']=c['k']
 else:kwargs['radius']=c['radius']
 if c['model']==2:kwargs['outlier_label']='most_frequent'
 model=kinds[c['model']](**kwargs);y=yc if c['model']%2==0 else yr;truth=tc if c['model']%2==0 else tr
 model.fit(x,y[:,0] if c['outputs']==1 else y);query=None if c['implicit'] else q
 prediction=model.predict(query);matrix=np.asarray(prediction).reshape(-1,c['outputs'])
 classes=np.array([],float);flat=np.array([],float)
 if c['model']%2==0:
  probability=model.predict_proba(query)
  if c['outputs']==1:probability=[probability];class_list=[model.classes_]
  else:class_list=model.classes_
  classes=np.concatenate(class_list);flat=np.concatenate([p.ravel() for p in probability])
 score_error=None
 try:score=float(model.score(query,truth[:,0] if c['outputs']==1 else truth))
 except (ValueError,TypeError) as error:score=np.nan;score_error=type(error).__name__+': '+str(error)
 return dict(values=[np.array(matrix.shape),matrix.ravel(),np.asarray(prediction).ravel(),classes,flat,np.array([score])],score_error=score_error)

def request(c,data,score):
 x,q,*_=data;m=0 if c['implicit'] else len(q)
 header=[c['model'],len(x),x.shape[1],c['outputs'],m,c['implicit'],c['k'],c['radius'],c['metric'],c['weights'],int(score)]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*([] if c['implicit'] else q)])+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 import sklearn.metrics._dist_metrics as dist
 import sklearn.metrics._pairwise_distances_reduction._argkmin as argmin
 import sklearn.metrics._pairwise_distances_reduction._radius_neighbors as radius
 paths=[Path(__file__),ROOT/'src/sklearn_neighbors.f90',ROOT/'app/reference_supervised_neighbor_metrics.f90',Path(np._core._multiarray_umath.__file__),*[Path(m.__file__) for m in [base,classification,regression,classifier_metrics,regressor_metrics,dist,argmin,radius]]]
 paths += [Path(mod.__file__) for mod in [scipy_distance,scipy_distance_pybind,scipy_distance_wrap,pairwise_source,extmath_source]]
 paths += [ROOT/'src/sklearn_neighbor_query.f90',ROOT/'src/sklearn_pairwise_chunks.f90',ROOT/'src/sklearn_pairwise_reductions.f90']
 paths+=list((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);inputs=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256();good=[];bad=[];score_bad=[];failures=[];groups=0
 for index,c in enumerate(fixtures()):
  data=matrices(c)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=source(c,data)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:
    wire=request(c,data,False);bad.append(dict(index=index,case=c,request=wire,error=type(error).__name__+': '+str(error)));inputs.update(wire.encode());continue
  wire=request(c,data,want['score_error'] is None);inputs.update(wire.encode());good.append(dict(index=index,case=c,request=wire,expected=want['values']))
  for values in want['values']:reference.update(np.asarray(values,dtype=np.float64).tobytes())
  if want['score_error']:score_bad.append(dict(index=index,case=c,request=request(c,data,True),error=want['score_error']))
 for offset in range(0,len(good),32):
  batch=good[offset:offset+32];run=subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),capture_output=True,text=True);lines=run.stdout.splitlines();at=0
  for v in batch:
   for field,want in enumerate(v['expected']):
    if at>=len(lines):failures.append(dict(index=v['index'],case=v['case'],field=field,error='missing output'));continue
    actual=np.fromstring(lines[at],sep=' ');at+=1;groups+=1;native.update(actual.tobytes())
    exact=field in [0,3] or (v['case']['model']%2==0 and field in [1,2])
    same=actual.shape==want.shape and (np.array_equal(actual,want) if exact else np.allclose(actual,want,rtol=3e-8,atol=3e-8,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
  if run.returncode or at!=len(lines):failures.append(dict(batch=offset,error='batch execution/framing',returncode=run.returncode,stderr=run.stderr[-1500:]))
 rejected=[];score_rejected=[]
 for cases,target in [(bad,rejected),(score_bad,score_rejected)]:
  for v in cases:
   run=subprocess.run([str(args.executable)],input=v['request'],capture_output=True,text=True);text=run.stdout+run.stderr
   if run.returncode and 'fscikit-learn:' in text and not any(s in text for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):target.append(v['index'])
   else:failures.append(dict(index=v['index'],case=v['case'],field='rejection' if target is rejected else 'score_rejection',returncode=run.returncode,output=text[-1200:]))
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.executable)==binary
 report=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,status='passed' if not failures else 'failed',configurations=len(good)+len(bad),accepted=len(good),groups=groups,source_rejections=[{k:v for k,v in row.items() if k!='request'} for row in bad],matching_rejections=rejected,source_score_rejections=[{k:v for k,v in row.items() if k!='request'} for row in score_bad],matching_score_rejections=score_rejected,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=inputs.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','source_rejections','matching_rejections','source_score_rejections','matching_score_rejections']})
 if failures:raise SystemExit(1)

if __name__=='__main__':main()
