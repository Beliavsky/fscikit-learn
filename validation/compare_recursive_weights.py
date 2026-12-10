"""Raw sklearn 1.6.1 references for recursive selector fit and CV weights."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.linear_model import Ridge,LogisticRegression,PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import get_scorer
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dense=lambda x:x.toarray()if issparse(x)else np.asarray(x)

def fixtures():
 cases=[]
 for seed in[7,42]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(36,6));z=rng.normal(size=(7,6))
  signal=2.1*x[:,1]-1.2*x[:,3];query=2.1*z[:,1]-1.2*z[:,3]
  noise=rng.normal(size=len(x))*.15;query_noise=rng.normal(size=len(z))*.15
  w=rng.uniform(.1,3,size=len(x));w[::11]=0
  qw=rng.uniform(.3,2,size=len(z));sw=rng.uniform(.1,3,size=len(x))
  for kind in range(3):
   if kind==0:y=signal+noise;truth=query+query_noise
   elif kind==1:y=np.where(signal>0,9,-4);truth=np.where(query>0,9,-4)
   else:y=np.exp(.3+.2*signal+noise);truth=np.exp(.3+.2*query+query_noise)
   def add(use_cv,role,storage,cv_mode=0,operation=0,integer_target=0,weighted=1):
    yy=np.rint(y)if integer_target else y;tt=np.rint(truth)if integer_target else truth
    scaled=int(seed==42 and role in[1,6]);named=int(role<4)
    scoring_mode=int(use_cv==1 and role>=4)
    key=f'{seed}_{kind}_{use_cv}_{role}_{storage}_{cv_mode}_{operation}_{integer_target}_{weighted}_{scoring_mode}'
    cases.append((key,x,z,yy,tt,w,qw,kind,use_cv,role,storage,scaled,weighted,named,cv_mode,operation,integer_target,sw,scoring_mode))
   for use_cv in[0,1]:
    for storage in[0,1,2]:
     for cv_mode in([0,1,2]if use_cv else[0]):
      for operation in[0,1]:
       for integer_target in[0,1]:add(use_cv,3,storage,cv_mode,operation,integer_target)
    for storage in[0,1]:add(use_cv,1,storage)
    for role in[4,6]:add(use_cv,role,0)
   for storage in[0,1,2]:add(1,3,storage,cv_mode=2,weighted=0)
 return cases

def source_case(case):
 key,x,z,y,truth,w,qw,kind,use_cv,role,storage,scaled,weighted,named,cv_mode,operation,integer_target,sw,scoring_mode=case
 base=[lambda:Ridge(alpha=.1,solver='lsqr',tol=1.e-10,max_iter=1000),
       lambda:LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500),
       lambda:PoissonRegressor(alpha=.1,tol=1.e-10,max_iter=100)][kind]()
 tail=Ridge(alpha=.3,solver='lsqr',tol=1.e-10,max_iter=1000)if kind==0 else sklearn.base.clone(base)
 selector=RFECV(base,min_features_to_select=1,step=2,cv=3)if use_cv else RFE(base,n_features_to_select=2,step=2)
 layout={5:0,6:1}.get(role,role)
 steps=([('scale',StandardScaler(with_mean=False))]if scaled else[])+[('select',selector)]
 if role in[3,4]:model=selector
 elif layout==1:model=Pipeline(steps)
 elif layout==2:model=Pipeline([('prefix',Pipeline(steps)),('tail',tail)])
 else:model=Pipeline(steps+[('tail',tail)])
 if role>=4:
  prefix=''if role==4 else'select__'
  axes={prefix+('min_features_to_select'if use_cv else'n_features_to_select'):[1,2],
        prefix+'estimator__'+('C'if kind==1 else'alpha'):[.1,.5]}
  with sklearn.config_context(enable_metadata_routing=True):
   outer_scoring=get_scorer('accuracy'if kind==1 else'r2').set_score_request(sample_weight=False)if scoring_mode else None
  model=GridSearchCV(model,axes,cv=3,scoring=outer_scoring)
 stored=[np.asarray,csr_matrix,csc_matrix][storage](x)
 if named:
  names=[f'feature_{j}'for j in range(x.shape[1])]
  stored=pd.DataFrame.sparse.from_spmatrix(stored,columns=names)if storage else pd.DataFrame(stored,columns=names)
 with warnings.catch_warnings(),sklearn.config_context(enable_metadata_routing=bool(use_cv)):
  warnings.simplefilter('ignore')
  fit_params={}
  if use_cv:
   base.set_fit_request(sample_weight=True)
   scorer=get_scorer('accuracy'if kind==1 else'r2')
   scorer.set_score_request(sample_weight='cv_sample_weight'if cv_mode else False)
   selector.scoring=scorer
   # GridSearchCV holds the same configured graph; configure before cloning.
   if isinstance(model,GridSearchCV):
    configured=model.estimator
    if isinstance(configured,Pipeline):configured.set_score_request(sample_weight=False)
    actual_selector=configured.named_steps['select']if isinstance(configured,Pipeline)else configured
    actual_selector.scoring=scorer;actual_selector.estimator.set_fit_request(sample_weight=True)
   if scaled:
    configured=model.estimator if isinstance(model,GridSearchCV)else model
    configured.named_steps['scale'].set_fit_request(sample_weight=False)
   if weighted:fit_params['sample_weight']=w
   if cv_mode:fit_params['cv_sample_weight']=w if cv_mode==1 else sw
  elif weighted:fit_params['select__sample_weight'if role in[1,6]else'sample_weight']=w
  if operation:training=model.fit_transform(stored,y,**fit_params)
  else:model.fit(stored,y,**fit_params)
  fitted=model.best_estimator_ if role>=4 else model
  view=(fitted if layout==1 else fitted.named_steps['prefix']if layout==2 else fitted[:-1])if role not in[3,4]else fitted
  observed=view.steps[-1][1]if isinstance(view,Pipeline)else view
  mapped=view.transform(z)
  expected={'shape':[int(observed.n_features_in_),int(observed.n_features_)],
   'support':observed.support_.astype(int).tolist(),'ranking':observed.ranking_.tolist(),
   'names':view.get_feature_names_out().tolist(),'transformed':dense(mapped).tolist(),
   'inverse':dense(view.inverse_transform(mapped)).tolist(),'prediction':fitted.predict(z).tolist()}
  if operation:expected['training_transformed']=dense(training).tolist()
  if kind==1:
   expected['probability']=fitted.predict_proba(z).tolist()
   expected['decision']=np.asarray(fitted.decision_function(z)).reshape(len(z),-1).tolist()
   if role not in[3,4]:expected['logs']=fitted.predict_log_proba(z).tolist()
  # Keep an ordinary score free of Pipeline's routed sample_weight=None.
  with sklearn.config_context(enable_metadata_routing=False):
   expected['score']=float(fitted.score(z,truth))
  # RFECV 1.6 requires explicit metadata requests for score weights.
  if use_cv:
   with sklearn.config_context(enable_metadata_routing=True):
    observed.scoring=get_scorer('accuracy'if kind==1 else'r2').set_score_request(sample_weight=True)
    if isinstance(fitted,Pipeline)and layout!=1:fitted.steps[-1][1].set_score_request(sample_weight=True)
    expected['weighted_score']=float(fitted.score(z,truth,sample_weight=qw))
  else:expected['weighted_score']=float(fitted.score(z,truth,sample_weight=qw))
  if use_cv:
   cv=observed.cv_results_;expected.update(counts=cv['n_features'].tolist(),mean=cv['mean_test_score'].tolist(),
    std=cv['std_test_score'].tolist(),splits=np.column_stack([cv[f'split{i}_test_score']for i in range(3)]).tolist())
  if role>=4:expected.update(best_index=int(model.best_index_)+1,best_score=float(model.best_score_),
    search_mean=model.cv_results_['mean_test_score'].tolist(),search_rank=model.cv_results_['rank_test_score'].tolist())
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 ap.add_argument('--reference-cache',type=Path);args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 r={'status':'running','oracle_policy':'raw_sklearn','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
    'pandas':pd.__version__,'generator_sha256':sha(__file__),'driver_sha256':sha(Path(__file__).resolve().parents[1]/'app/reference_recursive_weights_driver.f90'),
    'search_scoring_policy':'RFECV searches explicitly configure accuracy/R2 in both APIs; default-metadata diagnostic retained separately',
    'executable_sha256':sha(args.executable),'source_calls':0,'cache_hits':0,'cases':[],'failures':[]}
 cached={}
 if args.reference_cache:
  prior=json.loads(args.reference_cache.read_text());assert prior['status']=='passed'and prior['oracle_policy']=='raw_sklearn'
  assert all(prior[k]==r[k]for k in['sklearn','numpy','scipy','pandas','generator_sha256','driver_sha256'])
  cached={c['case']:c for c in prior['cases']};assert len(cached)==len(fixtures());r['reference_cache_sha256']=sha(args.reference_cache)
 for case in fixtures():
  key,x,z,y,truth,w,qw,kind,use_cv,role,storage,scaled,weighted,named,cv_mode,operation,integer_target,sw,scoring_mode=case;n,p=x.shape;m=len(z)
  data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
  with data.open('w',encoding='utf-8')as f:
   f.write(f'{n} {p} {m} {kind} {use_cv} {role} {storage} {scaled} {weighted} {named} {cv_mode} {operation} {integer_target} {scoring_mode}\n')
   for v in[y,truth,w,qw,sw]:np.savetxt(f,v[None],fmt='%.17g')
   np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
  if args.reference_cache:
   assert cached[key]['input_sha256']==sha(data),('cache input mismatch',key)
   expected=cached[key]['raw_reference'];r['cache_hits']+=1
  else:expected=source_case(case);r['source_calls']+=1
  run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
  record={'case':key,'input_sha256':sha(data),'raw_reference':expected,'returncode':run.returncode}
  if run.returncode:
   (out/(key+'_error.txt')).write_text(run.stdout+run.stderr);r['failures'].append({'case':key,'error':'native execution failed'})
  else:
   lines=iter(actual_file.read_text().splitlines());row=lambda:np.fromstring(next(lines),sep=' ')
   ints=lambda:np.fromstring(next(lines),sep=' ',dtype=int);matrix=lambda n:np.array([row()for _ in range(n)])
   actual={'shape':ints(),'support':ints(),'ranking':ints()};count=int(next(lines));actual['names']=[next(lines)for _ in range(count)]
   actual['transformed']=matrix(m);actual['inverse']=matrix(m)
   if operation:actual['training_transformed']=matrix(n)
   actual['prediction']=ints()if kind==1 else row()
   if kind==1:
    actual['probability']=matrix(m);actual['decision']=matrix(m)
    if role not in[3,4]:actual['logs']=matrix(m)
   actual['score']=float(next(lines));actual['weighted_score']=float(next(lines))
   if use_cv:
    stages=int(next(lines));actual.update(counts=ints(),mean=row(),std=row(),splits=matrix(stages))
   if role>=4:actual.update(best_index=int(next(lines)),best_score=float(next(lines)),search_mean=row(),search_rank=ints())
   assert list(lines)==[],key;record['actual_sha256']=sha(actual_file)
   for field,wanted in expected.items():
    try:
     if field=='names':assert actual[field]==wanted,(actual[field],wanted)
     elif field in['shape','support','ranking','counts','best_index','search_rank']or(field=='prediction'and kind==1):np.testing.assert_array_equal(actual[field],wanted)
     else:np.testing.assert_allclose(actual[field],wanted,rtol=3.e-7,atol=3.e-7,equal_nan=True)
    except AssertionError as error:r['failures'].append({'case':key,'field':field,'error':str(error)})
  r['cases'].append(record);(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
  if len(r['cases'])%12==0:print(f'{len(r["cases"])}/{len(fixtures())} cases; {len(r["failures"])} differences',flush=True)
 r['status']='failed'if r['failures']else'passed';(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 print(f'{len(r["cases"])} cases; {len(r["failures"])} differences',flush=True)
 if r['failures']:raise SystemExit(1)
if __name__=='__main__':main()
