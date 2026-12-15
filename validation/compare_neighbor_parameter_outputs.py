"""Raw named neighbor predictions, probabilities, scores and kwargs mutation."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor
import neighbor_parameter_reference as objects
ROOT=objects.ROOT;sha=objects.sha

def fixtures():
 for model in range(4):
  for metric,variants in objects.CASES.items():
   for variant in variants:
    powers=[1.,2.,3.] if metric=='minkowski' else [2.]
    storages=[0,1] if metric=='minkowski' and variant in ['none','p1','p2'] else [0]
    for power,storage,query_storage,pair,weights,outputs,implicit,selector in itertools.product(powers,storages,[0,1],
      [('signed',0),('binary',42)],['uniform','distance'],[1,2],[0,1],[0,1]):
     scenario,seed=pair
     yield dict(model=model,metric=metric,parameter_case=variant,power=power,storage=storage,query_storage=query_storage,
      scenario=scenario,seed=seed,weights=weights,outputs=outputs,implicit=implicit,n=9,p=4,m=3,k=1 if selector==0 else 3,radius=.3 if selector==0 else 3.)

def matrices(c):
 rng=np.random.RandomState(913+c['seed']);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(c['m'],c['p']))
 if c['metric']=='haversine':x=rng.uniform(-1,1,x.shape);q=rng.uniform(-1,1,q.shape)
 if c['scenario']=='binary':x=(x>0).astype(float);q=(q>0).astype(float)
 if c['scenario']=='zeros':x[:3]=0;q[1]=0
 x[1]=x[0];q[0]=x[0]
 i=np.arange(1,c['n']+1)[:,None];j=np.arange(1,c['outputs']+1)[None,:]
 yr=np.sin(i+2*j)+.1*i;yc=6*((i+j)%3)-4
 m=c['n'] if c['implicit'] else c['m'];at=np.arange(1,m+1)[:,None]
 tr=.2*at-.1*j;tc=6*((at+j)%3)-4
 if c['outputs']>1:yc=(i+j)%2;tc=(at+j)%2
 return x,q,yr,yc,tr,tc
def source(c,data):
 x,q,yr,yc,tr,tc=data;kinds=[KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor]
 kwargs=dict(algorithm='brute',metric=c['metric'],metric_params=objects.parameters(c['parameter_case'],c['p']),p=c['power'],weights=c['weights'])
 if c['model']<2:kwargs['n_neighbors']=c['k']
 else:kwargs['radius']=c['radius']
 if c['model']==2:kwargs['outlier_label']='most_frequent'
 model=kinds[c['model']](**kwargs);y=yc if c['model']%2==0 else yr;truth=tc if c['model']%2==0 else tr
 model.fit(sp.csr_matrix(x) if c['storage'] else x,y[:,0] if c['outputs']==1 else y);query=None if c['implicit'] else sp.csr_matrix(q) if c['query_storage'] else q
 prediction=model.predict(query);matrix=np.asarray(prediction).reshape(-1,c['outputs'])
 classes=np.array([],float);flat=np.array([],float)
 if c['model']%2==0:
  probability=model.predict_proba(query)
  if c['outputs']==1:probability=[probability];class_list=[model.classes_]
  else:class_list=model.classes_
  classes=np.concatenate(class_list);flat=np.concatenate([p.ravel() for p in probability])
 score_error=None
 try:score=float(model.score(query,truth[:,0] if c['outputs']==1 else truth))
 except (ValueError,TypeError) as error:score=np.nan;score_error=objects.error_text(error)
 return dict(values=[np.array(matrix.shape),matrix.ravel(),np.asarray(prediction).ravel(),classes,flat,np.array([score]),np.array([model.metric_params.get('p',np.nan)])],score_error=score_error)

def request(c,data,score):
 x,q,*_=data;m=0 if c['implicit'] else len(q)
 header=[c['model'],len(x),x.shape[1],c['outputs'],m,c['implicit'],c['k'],c['radius'],c['metric'],c['weights'],int(score),c['power'],c['parameter_case'],c['storage'],c['query_storage']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(map(str,row)) for row in [*x,*([] if c['implicit'] else q)])+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 paths=[Path(__file__),Path(objects.__file__),ROOT/'app/reference_neighbor_parameter_outputs.f90',*objects.reference_inputs()]
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_neighbor_metric_params','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors','sklearn_distance_metrics','sklearn_pairwise_distances']]
 frozen={str(p.resolve()):sha(p) for p in paths};binary=sha(args.executable);inputs=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 good=[];bad=[];score_bad=[];failures=[];groups=0
 for index,c in enumerate(fixtures()):
  data=matrices(c)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=source(c,data)
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as error:
    wire=request(c,data,False);bad.append(dict(index=index,case=c,request=wire,error=objects.error_text(error)));inputs.update(wire.encode());continue
  wire=request(c,data,want['score_error'] is None);inputs.update(wire.encode());good.append(dict(index=index,case=c,request=wire,expected=want['values']))
  for values in want['values']:reference.update(np.asarray(values,dtype=np.float64).tobytes())
  if want['score_error']:score_bad.append(dict(index=index,case=c,request=request(c,data,True),error=want['score_error']))
 batch_failures=[]
 def compare(batch,run):
  nonlocal groups
  lines=run.stdout.splitlines();at=0
  if run.returncode or len(lines)!=sum(len(v['expected']) for v in batch):
   failures.append(dict(index=batch[0]['index'],case=batch[0]['case'],error='execution or framing',returncode=run.returncode,stdout=run.stdout[-1500:],stderr=run.stderr[-1500:]));return
  for v in batch:
   for field,want in enumerate(v['expected']):
    line=lines[at];at+=1
    try:actual=np.array([float(token) for token in line.split()])
    except ValueError:
     failures.append(dict(index=v['index'],case=v['case'],field=field,error='nonnumeric output',output=line));continue
    groups+=1;native.update(actual.tobytes())
    exact=field in [0,3] or (v['case']['model']%2==0 and field in [1,2])
    same=actual.shape==want.shape and (np.array_equal(actual,want) if exact else np.allclose(actual,want,rtol=3e-8,atol=3e-8,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
 for offset in range(0,len(good),32):
  batch=good[offset:offset+32];run=subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),capture_output=True,text=True)
  if run.returncode or len(run.stdout.splitlines())!=sum(len(v['expected']) for v in batch):
   problem=dict(batch=offset,error='batch execution/framing',returncode=run.returncode,stdout=run.stdout[-1500:],stderr=run.stderr[-1500:])
   failures.append(problem);batch_failures.append(problem)
   for v in batch:compare([v],subprocess.run([str(args.executable)],input=v['request'],capture_output=True,text=True))
  else:compare(batch,run)
 print('Defined prediction comparisons complete:',len(good),'cases;',len(failures),'failure entries',flush=True)
 rejected=[];score_rejected=[]
 def reject(v):
  run=subprocess.run([str(args.executable)],input=v['request'],capture_output=True,text=True);return v,run
 for cases,target in [(bad,rejected),(score_bad,score_rejected)]:
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   for position,(v,run) in enumerate(pool.map(reject,cases),1):
    output=run.stdout+run.stderr
    if run.returncode and 'fscikit-learn:' in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']):target.append(v['index'])
    else:failures.append(dict(index=v['index'],case=v['case'],field='rejection' if target is rejected else 'score_rejection',returncode=run.returncode,output=output[-1200:]))
    if position%512==0:print('Prediction' if target is rejected else 'Score','rejection checks:',position,'/',len(cases),flush=True)
 assert all(sha(p)==h for p,h in frozen.items()) and sha(args.executable)==binary
 report=dict(status='passed' if not failures else 'failed',configurations=len(good)+len(bad),accepted=len(good),groups=groups,
  source_rejections=[{k:v for k,v in row.items() if k!='request'} for row in bad],matching_rejections=rejected,
  source_score_rejections=[{k:v for k,v in row.items() if k!='request'} for row in score_bad],matching_score_rejections=score_rejected,
  failures=failures,batch_failures=batch_failures,inputs=frozen,executable_sha256=binary,input_sha256=inputs.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),no_substitutions=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures','source_rejections','matching_rejections','source_score_rejections','matching_score_rejections','batch_failures']})
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
