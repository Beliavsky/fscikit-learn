"""Raw sklearn 1.6.1 RFE/RFECV dense, CSR and CSC reference corpus."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet,Lasso,LogisticRegression
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make_base(base):
 return [LinearRegression(),Ridge(alpha=.7,solver='lsqr',tol=1.e-10,max_iter=1000),
  ElasticNet(alpha=.05,l1_ratio=.4,tol=1.e-11,max_iter=10000),Lasso(alpha=.08,tol=1.e-11,max_iter=10000),
  LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500)][base]
def dense(x):return x.toarray()if issparse(x)else np.asarray(x)
def fixtures():
 cases=[]
 for seed,n,p in[(7,40,7),(42,37,6)]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(n,p))*np.linspace(.7,1.4,p);z=rng.normal(size=(9,p))
  for j in range(p):x[j,j]=0
  signal=2.3*x[:,1]-1.7*x[:,3];query=2.3*z[:,1]-1.7*z[:,3]
  regression=signal+rng.normal(size=n)*.3;query_regression=query+rng.normal(size=len(z))*.3
  for base,classes in[(0,0),(1,0),(2,0),(3,0),(4,2),(4,3)]:
   if classes:
    cuts=np.quantile(signal,np.arange(1,classes)/classes);y=np.digitize(signal,cuts);truth=np.digitize(query,cuts)
   else:y,truth=regression,query_regression
   for storage in[0,1,2]:
    for cv in[0,1]:
     for mode in range(4):
      target=([1,2,2,p+2]if cv else[0,1,p-1,p+2])[mode];step=[1.,2.,.4,100.][mode]
      cases.append((f'{seed}_{base}_{classes}_{storage}_{cv}_{mode}',x,z,y,truth,base,classes,storage,cv,target,step,3))
 for storage in[0,1,2]:
  for cv in[0,1]:
   cases.append((f'zero_{storage}_{cv}',np.zeros((12,40)),np.zeros((5,40)),np.zeros(12),np.zeros(5),1,0,storage,cv,1,2.,3))
  x=np.column_stack([np.arange(1.,9),np.cos(np.arange(1.,9)),np.sin(np.arange(1.,9))])
  cases.append((f'nan_{storage}',x,x[:5],np.arange(1.,9),np.arange(1.,6),0,0,storage,1,1,1.,8))
  rng=np.random.default_rng(991);x=rng.normal(size=(15,4));z=rng.normal(size=(5,4));y=np.array([-7]+[2]*7+[9]*7)
  cases.append((f'rare_{storage}',x,z,y,np.array([-7,2,9,2,9]),4,3,storage,1,1,1.,3))
 return cases
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 ap.add_argument('--reference-cache',type=Path);args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 r={'status':'running','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
  'oracle_policy':'raw_sklearn','executable_sha256':sha(args.executable),'cases':[],'failures':[],'source_calls':0,'cache_hits':0}
 cached={}
 if args.reference_cache:
  # Native differences do not invalidate independently computed Source results.
  prior=json.loads(args.reference_cache.read_text())
  assert prior['status']in['passed','failed']and prior['oracle_policy']=='raw_sklearn'
  assert len(prior['cases'])==len(fixtures())and len({c['case']for c in prior['cases']})==len(fixtures())
  assert all(c['returncode']==0 and 'raw_reference'in c for c in prior['cases'])
  assert(prior['sklearn'],prior['numpy'],prior['scipy'])==(sklearn.__version__,np.__version__,scipy.__version__)
  cached={c['case']:c for c in prior['cases']};r['reference_cache_sha256']=sha(args.reference_cache)
 for key,x,z,y,truth,base,classes,storage,use_cv,target,step,cv in fixtures():
  n,p=x.shape;m=len(z);data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
  with data.open('w')as f:
   f.write(f'{n} {p} {m} {base} {classes} {storage} {use_cv} {target} {step} {cv}\n')
   np.savetxt(f,np.asarray(y)[None],fmt='%.17g');np.savetxt(f,np.asarray(truth)[None],fmt='%.17g')
   np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
  if args.reference_cache:
   assert key in cached and cached[key]['input_sha256']==sha(data),('cache input mismatch',key)
   expected=cached[key]['raw_reference'];r['cache_hits']+=1
  else:
   convert=[np.asarray,csr_matrix,csc_matrix][storage];stored=convert(x);query=convert(z)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    source_step=int(step)if step>=1 else step
    model=(RFECV(make_base(base),step=source_step,min_features_to_select=target,cv=cv)if use_cv else
      RFE(make_base(base),step=source_step,n_features_to_select=None if target==0 else target)).fit(stored,y)
    mapped=model.transform(query);inverse=model.inverse_transform(mapped)
    expected={'shape':[int(model.n_features_in_),int(model.n_features_)],'support':model.get_support().astype(int).tolist(),
      'ranking':model.ranking_.tolist(),'transformed':dense(mapped).tolist(),'inverse':dense(inverse).tolist(),
      'coef':model.estimator_.coef_.tolist(),'intercept':np.atleast_1d(model.estimator_.intercept_).tolist(),
      'prediction':model.predict(query).tolist(),'score':float(model.score(query,truth))}
    if classes:
     expected.update(classes=model.estimator_.classes_.tolist(),probability=model.predict_proba(query).tolist(),
       decision=model.decision_function(query).reshape(m,-1).tolist())
    if use_cv:
     result=model.cv_results_;expected.update(counts=result['n_features'].tolist(),mean=result['mean_test_score'].tolist(),
       std=result['std_test_score'].tolist(),splits=np.column_stack([result[f'split{i}_test_score']for i in range(cv)]).tolist())
   r['source_calls']+=1
  run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
  record={'case':key,'input_sha256':sha(data),'raw_reference':expected,'returncode':run.returncode}
  if run.returncode:
   (out/(key+'_error.txt')).write_text(run.stdout+run.stderr);r['failures'].append({'case':key,'error':'native execution failed'})
  else:
   lines=iter(actual_file.read_text().splitlines());integers=lambda:np.fromstring(next(lines),sep=' ',dtype=int)
   row=lambda:np.fromstring(next(lines),sep=' ')
   matrix=lambda size:np.array([row()for _ in range(size)])
   actual={'shape':integers(),'support':integers(),'ranking':integers(),'transformed':matrix(m),'inverse':matrix(m)}
   if classes:actual['classes']=integers()
   actual['coef']=matrix(1 if classes==2 else classes)if classes else row()
   actual['intercept']=row();actual['prediction']=integers()if classes else row()
   if classes:actual['probability']=matrix(m);actual['decision']=matrix(m)
   actual['score']=float(next(lines))
   if use_cv:
    stages=int(next(lines));actual['counts']=integers();actual['mean']=row();actual['std']=row();actual['splits']=matrix(stages)
   assert list(lines)==[],key
   record['actual_sha256']=sha(actual_file)
   for name,wanted in expected.items():
    try:
     if name in['shape','support','ranking','classes','counts']or(name=='prediction'and classes):np.testing.assert_array_equal(actual[name],wanted)
     elif name in['transformed','inverse']:np.testing.assert_allclose(actual[name],wanted,atol=0,rtol=0,equal_nan=True)
     else:np.testing.assert_allclose(actual[name],wanted,atol=3.e-7,rtol=3.e-7,equal_nan=True)
    except AssertionError as error:r['failures'].append({'case':key,'field':name,'error':str(error)})
  r['cases'].append(record)
  (out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
  if len(r['cases'])%50==0:print(f'{len(r["cases"])}/300 cases, {len(r["failures"])} differences',flush=True)
 r['status']='passed'if not r['failures']else'failed'
 if args.reference_cache:assert len(cached)==len(r['cases'])
 (out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 print(f'{len(r["cases"])} raw recursive cases; {len(r["failures"])} differences',flush=True)
 if r['failures']:raise SystemExit(1)
if __name__=='__main__':main()
