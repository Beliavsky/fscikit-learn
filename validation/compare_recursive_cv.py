"""Raw sklearn 1.6.1 RFECV scorers, callbacks and explicit split plans."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.feature_selection import RFECV
from sklearn.linear_model import Ridge,LogisticRegression,PoissonRegressor,RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import get_scorer,get_scorer_names,mean_absolute_error,f1_score
from sklearn.model_selection import GridSearchCV,GroupKFold,TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.utils.metadata_routing import MetadataRequest
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
UNWEIGHTED={'adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score','homogeneity_score',
 'mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score','positive_likelihood_ratio','neg_negative_likelihood_ratio','neg_max_error'}
REGRESSION=['r2','neg_mean_absolute_error','neg_mean_squared_error','neg_root_mean_squared_error','explained_variance',
 'neg_median_absolute_error','neg_max_error','neg_mean_absolute_percentage_error','d2_absolute_error_score']
POSITIVE=REGRESSION+['neg_mean_gamma_deviance','neg_mean_poisson_deviance','neg_mean_squared_log_error','neg_root_mean_squared_log_error']
MULTI=['neg_log_loss','roc_auc_ovr','roc_auc_ovr_weighted','roc_auc_ovo','roc_auc_ovo_weighted','average_precision',
 'top_k_accuracy','f1_macro','balanced_accuracy','jaccard_macro','r2','neg_mean_squared_error']

def fixtures():
 cases=[]
 for seed in[7,42]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(36,6));z=rng.normal(size=(7,6))
  signal=2.1*x[:,1]-1.2*x[:,3];query=2.1*z[:,1]-1.2*z[:,3]
  noise=rng.normal(size=len(x))*.15;query_noise=rng.normal(size=len(z))*.15
  w=rng.uniform(.2,2,size=len(x));sw=rng.uniform(.2,2,size=len(x));qw=rng.uniform(.2,2,size=len(z))
  def add(kind,name,storage=0,plan=-1,weighted=0,score_weighted=0,integer=0,operation=0,role=0,callback=0,public=1):
   if kind in[1,4,5]:y=np.where(signal>0,9,1);truth=np.where(query>0,9,1)
   elif kind==2:
    y=np.where(signal<-.7,0,np.where(signal>.7,2,1));truth=np.where(query<-.7,0,np.where(query>.7,2,1))
   elif kind==3:y=np.exp(.3+.2*signal+noise);truth=np.exp(.3+.2*query+query_noise)
   else:y=signal+noise;truth=query+query_noise
   if integer:y=np.rint(y);truth=np.rint(truth)
   folds=None
   if plan==0:folds=[]
   elif plan==1:folds=[(np.r_[np.arange(23,-1,-1),2,2],np.array([35,33,31,29,27,25,23,23])),(np.arange(0,36,2),np.arange(35,0,-2))]
   elif plan==2:folds=[(np.arange(24),np.arange(35,23,-1))]
   elif plan==3:folds=list(TimeSeriesSplit(n_splits=3,gap=1).split(x))
   elif plan==4:folds=list(GroupKFold(n_splits=3).split(x,y,groups=np.repeat(np.arange(9),4)))
   elif plan==5:folds=[(np.arange(36),np.array([],dtype=int))]
   public=int(public and name not in UNWEIGHTED and not(kind==2 and name in['roc_auc_ovo','roc_auc_ovo_weighted']))
   key=f'{seed}_{kind}_{name}_{storage}_{plan}_{weighted}_{score_weighted}_{integer}_{operation}_{role}_{callback}_{public}'
   cases.append(dict(case=key,x=x,z=z,y=y,truth=truth,w=w,sw=sw,qw=qw,kind=kind,name=name,storage=storage,folds=folds,
    weighted=weighted,score_weighted=score_weighted,integer=integer,operation=operation,role=role,callback=callback,public=public))
  if seed==7:
   for name in get_scorer_names():add(1,name,integer=1)
  for kind,names in[(0,REGRESSION),(3,POSITIVE)]:
   for index,name in enumerate(names):
    for storage in[0,1,2]:add(kind,name,storage,plan=[-1,1,2,3,4][index%5],weighted=1,
     score_weighted=int(name not in UNWEIGHTED),integer=int(seed==42 and kind==0),operation=int(storage==0))
  for index,name in enumerate(MULTI):
   for storage in[0,1,2]:add(2,name,storage,plan=-1,weighted=1,score_weighted=int(name not in['roc_auc_ovo','roc_auc_ovo_weighted']))
  for kind in[1,4,5]:
   for name in['roc_auc','average_precision','neg_log_loss','balanced_accuracy']:
    for storage in[0,1,2]:add(kind,name,storage,plan=1,weighted=1,score_weighted=1)
  for kind in[0,1,2,3]:
   for storage in[0,1,2]:
    for plan in[1,2,3,4]:add(kind,'callback',storage,plan=plan,weighted=1,score_weighted=1,callback=1,operation=int(storage==0))
    add(kind,'constant',storage,plan=5,callback=2)
  for kind,name in[(0,'neg_mean_absolute_error'),(1,'neg_log_loss'),(2,'f1_macro'),(3,'neg_mean_poisson_deviance')]:
   for role in[1,2,3]:add(kind,name,role=role)
  for kind in[0,1]:add(kind,'neg_mean_squared_error'if kind==0 else'accuracy',plan=0)
 return cases

def source_case(c):
 kind=c['kind'];name=c['name'];x=c['x'];z=c['z'];y=c['y'];truth=c['truth']
 base=[lambda:Ridge(alpha=.1,solver='lsqr',tol=1.e-10,max_iter=1000),
  lambda:LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500),
  lambda:LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500),
  lambda:PoissonRegressor(alpha=.1,tol=1.e-10,max_iter=100),
  lambda:RidgeClassifier(alpha=.3,solver='lsqr',tol=1.e-10,max_iter=1000),
  lambda:RandomForestClassifier(n_estimators=7,max_depth=3,random_state=17)][kind]()
 request=MetadataRequest(owner='recursive_callback');request.score.add_request(param='sample_weight',alias='cv_sample_weight')
 def custom(model,X,y,sample_weight=None):
  if c['callback']==2:return 42.
  prediction=model.predict(X)
  value=-mean_absolute_error(y,prediction,sample_weight=sample_weight)if kind in[0,3]else f1_score(y,prediction,average='macro',sample_weight=sample_weight)
  return float(value-.001*X.shape[1]+(.125 if isinstance(model,RFECV)else 0))
 custom.get_metadata_routing=lambda:request
 with sklearn.config_context(enable_metadata_routing=True):
  base.set_fit_request(sample_weight=True)
  scorer=custom if c['callback']else get_scorer(name).set_score_request(sample_weight='cv_sample_weight')
 selector=RFECV(base,step=2,min_features_to_select=1,cv=c['folds']if c['folds']is not None else 3,scoring=scorer)
 model=selector
 if c['role']in[1,3]:model=Pipeline([('select',selector)])
 if c['role']>=2:
  axis='select__min_features_to_select'if c['role']==3 else'min_features_to_select'
  model=GridSearchCV(model,{axis:[1,2]},cv=3,scoring=None)
 fit_params={}
 if c['weighted']:fit_params['sample_weight']=c['w']
 if c['score_weighted']:fit_params['cv_sample_weight']=c['sw']
 stored=[np.asarray,csr_matrix,csc_matrix][c['storage']](x)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  try:
   with sklearn.config_context(enable_metadata_routing=bool(fit_params)):
    if c['operation']:training=model.fit_transform(stored,y,**fit_params)
    else:model.fit(stored,y,**fit_params)
   fitted=model.best_estimator_ if c['role']>=2 else model
   observed=fitted.named_steps['select']if isinstance(fitted,Pipeline)else fitted
   expected={'count':int(observed.n_features_),'support':observed.support_.astype(int).tolist(),'ranking':observed.ranking_.tolist(),
    'transformed':np.asarray(observed.transform(z)).tolist(),'prediction':observed.predict(z).tolist()}
   with sklearn.config_context(enable_metadata_routing=False):expected['score']=float(observed.score(z,truth))
   if c['public']:
    with sklearn.config_context(enable_metadata_routing=True):
     if c['callback']:
      request=MetadataRequest(owner='recursive_callback');request.score.add_request(param='sample_weight',alias=True)
     else:observed.scoring.set_score_request(sample_weight=True)
     expected['weighted_score']=float(observed.score(z,truth,sample_weight=c['qw']))
   cv=observed.cv_results_;expected.update(counts=cv['n_features'].tolist(),mean=cv['mean_test_score'].tolist(),std=cv['std_test_score'].tolist(),
    splits=np.column_stack([cv[f'split{i}_test_score']for i in range(len(c['folds'])if c['folds']is not None else 3)]).tolist())
   if c['operation']:expected['training']=training.toarray().tolist()if hasattr(training,'toarray')else np.asarray(training).tolist()
   if c['role']:
    with sklearn.config_context(enable_metadata_routing=False):expected['delegated_score']=float(fitted.score(z,truth))
   if c['role']>=2:expected.update(best_index=int(model.best_index_)+1,best_score=float(model.best_score_),
    search_mean=model.cv_results_['mean_test_score'].tolist(),search_rank=model.cv_results_['rank_test_score'].tolist())
  except Exception as error:return {'accepted':False,'raw_rejection':{'type':type(error).__name__,'message':str(error)}}
 return {'accepted':True,'raw_reference':expected}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 ap.add_argument('--reference-cache',type=Path);args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 cases=fixtures();r={'status':'running','oracle_policy':'raw_sklearn','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
 'generator_sha256':sha(__file__),'driver_sha256':sha(Path(__file__).resolve().parents[1]/'app/reference_recursive_cv_driver.f90'),
 'executable_sha256':sha(args.executable),'source_calls':0,'cache_hits':0,'cases':[],'matching_rejections':[],'failures':[]}
 cached={}
 if args.reference_cache:
  prior=json.loads(args.reference_cache.read_text());assert prior['status']=='passed'and prior['oracle_policy']=='raw_sklearn'
  assert all(prior[k]==r[k]for k in['sklearn','numpy','scipy','generator_sha256','driver_sha256'])
  cached={c['case']:c for c in prior['cases']};assert len(cached)==len(cases);r['reference_cache_sha256']=sha(args.reference_cache)
 for c in cases:
  key=c['case'];x=c['x'];z=c['z'];n,p=x.shape;m=len(z);data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
  with data.open('w')as f:
   f.write(f"{n} {p} {m} {c['kind']} {c['storage']} {len(c['folds'])if c['folds']is not None else -1} {c['weighted']} {c['score_weighted']} {c['integer']} {c['operation']} {c['role']} {c['callback']} {c['public']}\n{c['name']}\n")
   for v in[c['y'],c['truth'],c['w'],c['sw'],c['qw']]:np.savetxt(f,v[None],fmt='%.17g')
   np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
   for train,test in(c['folds']or[]):
    f.write(f'{len(train)} {len(test)}\n')
    if len(train):np.savetxt(f,(train+1)[None],fmt='%d')
    if len(test):np.savetxt(f,(test+1)[None],fmt='%d')
  if args.reference_cache:
   assert cached[key]['input_sha256']==sha(data),('cache input mismatch',key)
   reference={k:cached[key][k]for k in['accepted','raw_reference','raw_rejection']if k in cached[key]};r['cache_hits']+=1
  else:reference=source_case(c);r['source_calls']+=1
  run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
  record={'case':key,'input_sha256':sha(data),**reference,'returncode':run.returncode}
  if not reference['accepted']:
   output=run.stdout+run.stderr;(out/(key+'_rejection.txt')).write_text(output)
   if run.returncode and'fscikit-learn:'in output and'Fortran runtime error'not in output and'SIGFPE'not in output:r['matching_rejections'].append(key)
   else:r['failures'].append({'case':key,'error':'Source rejected but native rejection did not match'})
  elif run.returncode:
   (out/(key+'_error.txt')).write_text(run.stdout+run.stderr);r['failures'].append({'case':key,'error':'Source accepted but native execution failed'})
  else:
   lines=iter(actual_file.read_text().splitlines());row=lambda:np.fromstring(next(lines),sep=' ');ints=lambda:np.fromstring(next(lines),sep=' ',dtype=int)
   matrix=lambda n:np.array([row()for _ in range(n)])
   actual={'count':int(next(lines)),'support':ints(),'ranking':ints(),'transformed':matrix(m),'prediction':row(),'score':float(next(lines))}
   if c['public']:actual['weighted_score']=float(next(lines))
   stages=int(next(lines));actual.update(counts=ints(),mean=row(),std=row(),splits=matrix(stages))
   if c['operation']:actual['training']=matrix(n)
   if c['role']:actual['delegated_score']=float(next(lines))
   if c['role']>=2:actual.update(best_index=int(next(lines)),best_score=float(next(lines)),search_mean=row(),search_rank=ints())
   assert list(lines)==[],key;record['actual_sha256']=sha(actual_file)
   for field,wanted in reference['raw_reference'].items():
    try:
     if field in['count','support','ranking','counts','best_index','search_rank']or(field=='prediction'and c['kind']not in[0,3]):np.testing.assert_array_equal(actual[field],wanted)
     else:np.testing.assert_allclose(actual[field],wanted,atol=4.e-7,rtol=4.e-7,equal_nan=True)
    except AssertionError as error:r['failures'].append({'case':key,'field':field,'error':str(error)})
  r['cases'].append(record);(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
  if len(r['cases'])%25==0:print(f'{len(r["cases"])}/{len(cases)} cases; {len(r["failures"])} differences',flush=True)
 r['status']='failed'if r['failures']else'passed';(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 print(f'{len(cases)} cases; {len(r["matching_rejections"])} matching rejections; {len(r["failures"])} differences',flush=True)
 if r['failures']:raise SystemExit(1)
if __name__=='__main__':main()
