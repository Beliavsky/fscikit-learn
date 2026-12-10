"""Raw sklearn references for configured RFE/RFECV bases and legacy overrides."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.dummy import DummyRegressor
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dense=lambda x:x.toarray()if issparse(x)else np.asarray(x)
def base_model(kind):
 return [lambda:Ridge(alpha=.7,solver='lsqr',tol=1.e-10,max_iter=1000),
  lambda:LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500,warm_start=True),lambda:DummyRegressor()][kind]()
def dummy_importance(estimator):return np.arange(1.,estimator.n_features_in_+1)
def fixtures():
 cases=[]
 for seed,p in[(7,5),(42,6)]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(36,p));z=rng.normal(size=(7,p))
  signal=2.1*x[:,1]-1.2*x[:,3];query=2.1*z[:,1]-1.2*z[:,3]
  names=[f'feature_{j}'for j in range(p)]
  for kind in[0,1,2]:
   for storage in[0,1,2]:
    for use_cv in[0,1]:
     for prefit in[0,1]:
      for target_kind in[0,1]:
       y=np.where(signal>0,9,-4)if kind==1 else signal+rng.normal(size=len(x))*.2
       truth=np.where(query>0,9,-4)if kind==1 else query+rng.normal(size=len(z))*.2
       if target_kind:y=np.rint(y);truth=np.rint(truth)
       value=1 if use_cv else .4;mode=0 if use_cv else 1;named=(storage+prefit)%2
       cases.append((f'{seed}_{kind}_{storage}_{use_cv}_{prefit}_{target_kind}',x,z,y,truth,names,kind,storage,use_cv,mode,value,2.,3,named,target_kind,prefit,0))
  y=np.where(signal>0,9,-4);truth=np.where(query>0,9,-4)
  for storage in[0,1,2]:
   for use_cv in[0,1]:
    for prefit in[0,1]:
     for target_kind in[0,1]:
      for action in[1,2]:
       value=1 if use_cv else .4;mode=0 if use_cv else 1;named=(storage+prefit)%2
       cases.append((f'override_{seed}_{storage}_{use_cv}_{prefit}_{target_kind}_{action}',x,z,y,truth,names,0,storage,use_cv,mode,value,2.,3,named,target_kind,prefit,action))
 return cases
def source_case(case):
 key,x,z,y,truth,names,kind,storage,use_cv,mode,value,step,cv,named,integer_target,prefit,action=case
 convert=[np.asarray,csr_matrix,csc_matrix][storage];stored=convert(x);query=convert(z)
 if named:
  if storage:
   stored=pd.DataFrame.sparse.from_spmatrix(stored,columns=names);query=pd.DataFrame.sparse.from_spmatrix(query,columns=names)
  else:stored=pd.DataFrame(stored,columns=names);query=pd.DataFrame(query,columns=names)
 params=dict(step=int(step)if step>=1 else step,importance_getter=dummy_importance if kind==2 else'auto')
 constructor=base_model(kind)
 if prefit:constructor.fit(x,y)
 actual_base=constructor
 if action:
  actual_base=base_model(1)
  if prefit:actual_base.fit(x,y)
 def build(base):
  return (RFECV(base,min_features_to_select=int(value),cv=cv,**params)if use_cv else
   RFE(base,n_features_to_select=float(value)if mode else(None if value==0 else int(value)),**params))
 model=build(actual_base)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  try:model.fit(stored,y)
  except Exception as error:return {'accepted':False,'raw_rejection':{'type':type(error).__name__,'message':str(error)}}
  if action==2:model=build(constructor).fit(stored,y)
  final_kind=1 if action==1 else kind
  mapped=model.transform(query);count=int(model.n_features_)
  expected={'shape':[model.n_features_in_,count],'support':model.support_.astype(int).tolist(),'ranking':model.ranking_.tolist(),
   'names':model.get_feature_names_out().tolist(),'provided_names':model.get_feature_names_out(names).tolist(),
   'stored_names':int(hasattr(model,'feature_names_in_')),'prototype_info':[prefit,x.shape[1]if prefit else 0,int(final_kind==1)],'transformed':dense(mapped).tolist(),
   'prediction':model.predict(query).tolist(),'score':float(model.score(query,truth))}
  if count:expected['inverse']=dense(model.inverse_transform(mapped)).tolist()
  if final_kind==1:expected['probability']=model.predict_proba(query).tolist()
  if use_cv:
   results=model.cv_results_;expected.update(counts=results['n_features'].tolist(),mean=results['mean_test_score'].tolist(),
    std=results['std_test_score'].tolist(),splits=np.column_stack([results[f'split{i}_test_score']for i in range(cv)]).tolist())
 return {'accepted':True,'raw_reference':expected}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 ap.add_argument('--reference-cache',type=Path);args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 r={'status':'running','oracle_policy':'raw_sklearn','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,
  'generator_sha256':sha(__file__),'driver_sha256':sha(Path(__file__).resolve().parents[1]/'app/reference_recursive_configured_driver.f90'),
  'executable_sha256':sha(args.executable),'source_calls':0,'cache_hits':0,'cases':[],'matching_rejections':[],'failures':[]}
 cached={}
 if args.reference_cache:
  prior=json.loads(args.reference_cache.read_text());assert prior['status']=='passed'and prior['oracle_policy']=='raw_sklearn'
  assert all(prior[k]==r[k]for k in['sklearn','numpy','scipy','pandas'])
  cached={c['case']:c for c in prior['cases']};assert len(cached)==len(fixtures())
  r['reference_cache_sha256']=sha(args.reference_cache)
 for case in fixtures():
  key,x,z,y,truth,names,kind,storage,use_cv,mode,value,step,cv,named,integer_target,prefit,action=case
  n,p=x.shape;m=len(z);data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
  with data.open('w',encoding='utf-8')as f:
   f.write(f'{n} {p} {m} {kind} {storage} {use_cv} {mode} {value} {step} {cv} {named} {integer_target} {prefit} {action}\n')
   np.savetxt(f,y[None],fmt='%.17g');np.savetxt(f,truth[None],fmt='%.17g');np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
   f.write('\n'.join(names)+'\n')
  if args.reference_cache:
   assert key in cached and cached[key]['input_sha256']==sha(data),('cache input mismatch',key)
   reference={k:cached[key][k]for k in['accepted','raw_reference','raw_rejection']if k in cached[key]};r['cache_hits']+=1
  else:reference=source_case(case);r['source_calls']+=1
  run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
  record={'case':key,'input_sha256':sha(data),**reference,'returncode':run.returncode}
  if not reference['accepted']:
   output=run.stdout+run.stderr;(out/(key+'_rejection.txt')).write_text(output)
   if run.returncode and'fscikit-learn:'in output and'Fortran runtime error'not in output and'SIGFPE'not in output:
    r['matching_rejections'].append(key)
   else:r['failures'].append({'case':key,'error':'Source rejected but native rejection did not match'})
  elif run.returncode:
   (out/(key+'_error.txt')).write_text(run.stdout+run.stderr);r['failures'].append({'case':key,'error':'Source accepted but native execution failed'})
  else:
   expected=reference['raw_reference'];lines=iter(actual_file.read_text(encoding='utf-8').splitlines())
   row=lambda:np.fromstring(next(lines),sep=' ');integers=lambda:np.fromstring(next(lines),sep=' ',dtype=int)
   matrix=lambda size:np.array([row()for _ in range(size)])
   actual={'shape':integers(),'support':integers(),'ranking':integers()};count=int(next(lines))
   actual['names']=[next(lines)for _ in range(count)];actual['provided_names']=[next(lines)for _ in range(count)]
   actual['stored_names']=int(next(lines));actual['prototype_info']=integers();actual['transformed']=matrix(m)
   if count:actual['inverse']=matrix(m)
   final_kind=1 if action==1 else kind
   actual['prediction']=integers()if final_kind==1 else row()
   if final_kind==1:actual['probability']=matrix(m)
   actual['score']=float(next(lines))
   if use_cv:
    stages=int(next(lines));actual['counts']=integers();actual['mean']=row();actual['std']=row();actual['splits']=matrix(stages)
   assert list(lines)==[],key;record['actual_sha256']=sha(actual_file)
   for name,wanted in expected.items():
    try:
     if name in['names','provided_names']:assert actual[name]==wanted,(actual[name],wanted)
     elif name in['shape','support','ranking','stored_names','counts','prototype_info']or(name=='prediction'and final_kind==1):np.testing.assert_array_equal(actual[name],wanted)
     else:np.testing.assert_allclose(actual[name],wanted,atol=0 if name in['transformed','inverse']else 3.e-7,
      rtol=0 if name in['transformed','inverse']else 3.e-7,equal_nan=True)
    except AssertionError as error:r['failures'].append({'case':key,'field':name,'error':str(error)})
  r['cases'].append(record);(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
  if len(r['cases'])%50==0:print(f'{len(r["cases"])}/{len(fixtures())} cases; {len(r["failures"])} differences',flush=True)
 r['status']='failed'if r['failures']else'passed';(out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 print(f'{len(r["cases"])} cases; {len(r["matching_rejections"])} matching rejections; {len(r["failures"])} differences',flush=True)
 if r['failures']:raise SystemExit(1)
if __name__=='__main__':main()
