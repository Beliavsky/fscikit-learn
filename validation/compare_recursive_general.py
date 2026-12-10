"""Raw sklearn references for recursive selection with general native bases."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.linear_model import Ridge,RidgeClassifier,SGDRegressor,SGDClassifier
from sklearn.tree import DecisionTreeRegressor,ExtraTreeRegressor,DecisionTreeClassifier,ExtraTreeClassifier
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,RandomForestClassifier,ExtraTreesClassifier
from sklearn.svm import LinearSVC,LinearSVR,SVC,SVR,NuSVC,NuSVR
from sklearn.naive_bayes import GaussianNB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dense=lambda x:x.toarray()if issparse(x)else np.asarray(x)
CLASSIFIERS={5,6,7,8,10,11,12,14,16,17}
def base_model(kind):
 trees=dict(max_depth=4,random_state=7)
 forest=dict(n_estimators=7,max_depth=4,random_state=7,max_features=1.)
 sgd=dict(max_iter=300,tol=None,random_state=7,shuffle=True,learning_rate='invscaling',eta0=.01,power_t=.25)
 return [lambda:Ridge(alpha=.7,solver='lsqr',tol=1.e-10,max_iter=1000),
  lambda:DecisionTreeRegressor(**trees),lambda:ExtraTreeRegressor(**trees),
  lambda:RandomForestRegressor(**forest),lambda:ExtraTreesRegressor(**forest),
  lambda:DecisionTreeClassifier(**trees),lambda:ExtraTreeClassifier(**trees),
  lambda:RandomForestClassifier(**forest),lambda:ExtraTreesClassifier(**forest),
  lambda:SGDRegressor(**sgd),lambda:SGDClassifier(loss='log_loss',**sgd),
  lambda:RidgeClassifier(alpha=.7,solver='lsqr',tol=1.e-10,max_iter=1000),
  lambda:LinearSVC(C=.7,dual=False,tol=1.e-10,max_iter=5000,random_state=7),
  lambda:LinearSVR(C=.7,dual=False,loss='squared_epsilon_insensitive',tol=1.e-10,max_iter=5000,random_state=7),
  lambda:SVC(C=.7,kernel='linear',tol=1.e-8),lambda:SVR(C=.7,kernel='linear',tol=1.e-8),lambda:GaussianNB(),
  lambda:NuSVC(nu=.4,kernel='linear',tol=1.e-8),lambda:NuSVR(C=.7,nu=.4,kernel='linear',tol=1.e-8)][kind]()
def getter_function(model):return model.coef_+np.arange(model.coef_.shape[-1])*.25
def fixtures():
 cases=[]
 for seed in[7,42]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(36,5));z=rng.normal(size=(7,5))
  signal=2.1*x[:,1]-1.3*x[:,3];query=2.1*z[:,1]-1.3*z[:,3]
  yr=signal+rng.normal(size=len(x))*.2;truth=query+rng.normal(size=len(z))*.2
  for kind in[*range(16),17,18]:
   for classes in([2,3]if kind in CLASSIFIERS else[0]):
    cuts=np.quantile(signal,np.arange(1,classes)/classes)if classes else[]
    y=np.array([-4,2,9])[np.digitize(signal,cuts)]if classes else yr
    answer=np.array([-4,2,9])[np.digitize(query,cuts)]if classes else truth
    for storage in[0,1,2]:
     for cv in[0,1]:
      target=1 if cv else 2;step=.4 if seed==7 else 2.
      getter=(2 if kind in range(1,9)else 1)if seed==42 else 0
      proba=int(kind in[5,6,7,8,10]);decision=int(kind in[10,11,12,14,17]);target_kind=storage%2 if classes else 0
      cases.append((f'{seed}_{kind}_{classes}_{storage}_{cv}',x,z,y,answer,kind,classes,storage,cv,target,step,3,getter,proba,decision,target_kind))
  for storage in[0,1,2]:
   for cv in[0,1]:cases.append((f'callback_{seed}_{storage}_{cv}',x,z,yr,truth,0,0,storage,cv,1 if cv else 2,1.,3,3,0,0,0))
   cases.append((f'int_reg_{seed}_{storage}',x,z,np.rint(yr),np.rint(truth),0,0,storage,0,2,1.,3,1,0,0,1))
  y=np.where(signal>0,9,-4);answer=np.where(query>0,9,-4)
  for cv in[0,1]:cases.append((f'no_importance_{seed}_{cv}',x,z,y,answer,16,2,0,cv,7,1.,3,0,1,0,1))
 return cases
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 ap.add_argument('--reference-cache',type=Path);args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 r={'status':'running','oracle_policy':'raw_sklearn','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
  'generator_sha256':sha(__file__),'driver_sha256':sha(Path(__file__).resolve().parents[1]/'app/reference_recursive_general_driver.f90'),
  'executable_sha256':sha(args.executable),'source_calls':0,'cache_hits':0,'cases':[],'failures':[]}
 cached={}
 if args.reference_cache:
  prior=json.loads(args.reference_cache.read_text());assert prior['oracle_policy']=='raw_sklearn'and prior['status']in['passed','failed']
  assert(prior['sklearn'],prior['numpy'],prior['scipy'])==(sklearn.__version__,np.__version__,scipy.__version__)
  assert len(prior['cases'])==len(fixtures())and all(c['returncode']==0 for c in prior['cases'])
  cached={c['case']:c for c in prior['cases']};assert len(cached)==len(fixtures())
  r['reference_cache_sha256']=sha(args.reference_cache)
 for case in fixtures():
  key,x,z,y,truth,kind,classes,storage,use_cv,target,step,cv,getter,proba,decision,target_kind=case
  n,p=x.shape;m=len(z);data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
  with data.open('w')as f:
   f.write(f'{n} {p} {m} {kind} {classes} {storage} {use_cv} {target} {step} {cv} {getter} {proba} {decision} {target_kind}\n')
   np.savetxt(f,y[None],fmt='%.17g');np.savetxt(f,truth[None],fmt='%.17g');np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
  if args.reference_cache:
   assert key in cached and cached[key]['input_sha256']==sha(data),('cache input mismatch',key)
   expected=cached[key]['raw_reference'];r['cache_hits']+=1
  else:
   stored=[np.asarray,csr_matrix,csc_matrix][storage](x);query=[np.asarray,csr_matrix,csc_matrix][storage](z)
   getter_arg=['auto','coef_','feature_importances_',getter_function][getter]
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    params=dict(step=int(step)if step>=1 else step,importance_getter=getter_arg)
    model=(RFECV(base_model(kind),min_features_to_select=target,cv=cv,**params)if use_cv else
      RFE(base_model(kind),n_features_to_select=target,**params)).fit(stored,y)
    mapped=model.transform(query);inverse=model.inverse_transform(mapped)
    expected={'shape':[model.n_features_in_,int(model.n_features_)],'support':model.support_.astype(int).tolist(),
     'ranking':model.ranking_.tolist(),'transformed':dense(mapped).tolist(),'inverse':dense(inverse).tolist(),
     'prediction':model.predict(query).tolist(),'score':float(model.score(query,truth))}
    if kind!=16:
     raw=(getter_function(model.estimator_)if getter==3 else getattr(model.estimator_,'coef_',None))
     if raw is None:raw=model.estimator_.feature_importances_
     raw=dense(raw);expected['importance']=(raw**2 if raw.ndim==1 else(raw**2).sum(axis=0)).tolist()
    if proba:expected['probability']=model.predict_proba(query).tolist()
    if decision:expected['decision']=model.decision_function(query).reshape(m,-1).tolist()
    if use_cv:
     result=model.cv_results_;expected.update(counts=result['n_features'].tolist(),mean=result['mean_test_score'].tolist(),
      std=result['std_test_score'].tolist(),splits=np.column_stack([result[f'split{i}_test_score']for i in range(cv)]).tolist())
   r['source_calls']+=1
  run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
  record={'case':key,'input_sha256':sha(data),'raw_reference':expected,'returncode':run.returncode}
  if run.returncode:
   (out/(key+'_error.txt')).write_text(run.stdout+run.stderr);r['failures'].append({'case':key,'error':'native execution failed'})
  else:
   lines=iter(actual_file.read_text().splitlines());row=lambda:np.fromstring(next(lines),sep=' ')
   integers=lambda:np.fromstring(next(lines),sep=' ',dtype=int);matrix=lambda size:np.array([row()for _ in range(size)])
   actual={'shape':integers(),'support':integers(),'ranking':integers(),'transformed':matrix(m),'inverse':matrix(m)}
   if kind!=16:actual['importance']=row()
   actual['prediction']=integers()if classes else row();actual['score']=float(next(lines))
   if proba:actual['probability']=matrix(m)
   if decision:actual['decision']=matrix(m)
   if use_cv:
    stages=int(next(lines));actual['counts']=integers();actual['mean']=row();actual['std']=row();actual['splits']=matrix(stages)
   assert list(lines)==[],key;record['actual_sha256']=sha(actual_file)
   for name,wanted in expected.items():
    try:
     if name in['shape','support','ranking','counts']or(name=='prediction'and classes):np.testing.assert_array_equal(actual[name],wanted)
     else:np.testing.assert_allclose(actual[name],wanted,atol=0 if name in['transformed','inverse']else 3.e-7,
       rtol=0 if name in['transformed','inverse']else 3.e-7,equal_nan=True)
    except AssertionError as error:r['failures'].append({'case':key,'field':name,'error':str(error)})
  r['cases'].append(record);(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
  if len(r['cases'])%25==0:print(f'{len(r["cases"])}/{len(fixtures())} cases; {len(r["failures"])} differences',flush=True)
 r['status']='failed'if r['failures']else'passed';(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 print(f'{len(r["cases"])} raw cases; {len(r["failures"])} differences',flush=True)
 if r['failures']:raise SystemExit(1)
if __name__=='__main__':main()
