"""Actual sklearn RANSAC/TheilSen fits with interleaved outer/inner traces."""
from pathlib import Path
import hashlib,itertools,json,math,os,subprocess,sys,warnings
from unittest.mock import patch
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.base import clone
from sklearn.linear_model import RANSACRegressor,TheilSenRegressor
import sklearn.linear_model._theil_sen as theil_source
import sklearn.linear_model._ransac as ransac_source
import build_ransac_theil as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def arrays(ds,rank):
 n,p=[(18,1),(24,2),(30,3)][ds];rng=np.random.RandomState(403+ds)
 x=rng.normal(size=(n,p));x[:,0]=np.arange(n)
 y=.7+x@np.linspace(-.02,1.1,p)+rng.normal(scale=.015,size=n);y[::6]+=3
 y=np.repeat(y[:,None],max(1,rank),axis=1)
 q=rng.normal(size=(7,p));q[:,0]=np.linspace(0,n,7)
 w=1+.1*(np.arange(n)%4)
 return x,y,w,q

def options(n,p,profile):
 return [dict(sub=0,pop=5,iterations=300,minimum=p+3,threshold=.16,trials=16,skips=2147483647,probability=.99,stopscore=1e300),
         dict(sub=n,pop=5,iterations=300,minimum=n,threshold=1000.,trials=3,skips=2147483647,probability=0.,stopscore=1e300),
         dict(sub=0,pop=7,iterations=300,minimum=.3,threshold=.3,trials=16,skips=3,probability=.99,stopscore=1e300),
         dict(sub=p+2,pop=3,iterations=1,minimum=p+3,threshold=1000.,trials=6,skips=2147483647,probability=1.,stopscore=.8)][profile]

def oracle(x,y,w,q,c):
 records=[];expected=[];stages=[];counts=[0,0];latest=[]
 def valid_data(xx,yy):
  counts[0]+=1;values=xx.toarray() if hasattr(xx,'toarray') else xx
  records.extend([('D',np.array([len(xx.toarray() if hasattr(xx,'toarray') else xx)])),('ids',np.rint(values[:,0]).astype(int)+1)])
  return c['profile']!=2 or counts[0]%3!=0
 def valid_model(model,xx,yy):
  counts[1]+=1;selected=latest[-1]
  records.extend([('M',np.array([model.n_subpopulation_,selected.shape[1],model.n_iter_])),('inner',selected.ravel(order='F')),
                  ('coefficients',np.r_[model.coef_,model.intercept_,model.breakdown_])])
  return c['profile']!=2 or counts[1]%4!=0
 base=TheilSenRegressor(fit_intercept=bool(c['intercept']),n_subsamples=c['sub'] or None,max_subpopulation=c['pop'],
                       max_iter=c['iterations'],tol=1e-14 if c['iterations']==1 else 1e-6,random_state=999,n_jobs=1)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  if c['prefit']:base.fit(x,2*y[:,0]);before=base.predict(x).copy()
 base.set_params(random_state=-17)
 model=RANSACRegressor(estimator=base,min_samples=None if c['missing'] else c['minimum'],residual_threshold=c['threshold'],
                       max_trials=c['trials'],max_skips=c['skips'],stop_probability=c['probability'],stop_score=c['stopscore'],
                       random_state=c['seed'],is_data_valid=valid_data,is_model_valid=valid_model,
                       loss=['absolute_error','squared_error',lambda yy,yp:1.3*np.abs(np.ravel(yy)-np.ravel(yp))][c['loss']])
 target=y[:,0] if c['rank']==0 else y
 stored=x if c['storage']==0 else csr_matrix(x) if c['storage']==1 else csc_matrix(x)
 original=theil_source._lstsq
 def capture(X,y,indices,fit_intercept):
  latest.append(np.array(indices,copy=True)+1);return original(X,y,indices,fit_intercept)
 source_error=None
 for stage in (1,2):
  counts[:]=[0,0];records.append(('STAGE',np.array([stage])))
  try:
   with warnings.catch_warnings(),patch.object(theil_source,'_lstsq',capture):
    warnings.simplefilter('ignore');model.fit(stored,target,**({'sample_weight':w} if c['weighted'] else {}))
   fitted=model.estimator_;selected=latest[-1]
   with sklearn.config_context(enable_metadata_routing=True):
    base.set_score_request(sample_weight=True)
    fitted.set_score_request(sample_weight=True)
    weighted_scores=[model.score(csr_matrix(x),y,sample_weight=w),model.score(csc_matrix(x),y,sample_weight=w)]
   fields=[model.inlier_mask_.astype(int),[model.n_trials_,model.n_skips_no_inliers_,model.n_skips_invalid_data_,model.n_skips_invalid_model_,
           math.ceil(c['minimum']*len(x)) if c['profile']==2 else int(c['minimum']),x.shape[1],1],
           model.predict(x),model.predict(csr_matrix(q)),model.predict(csc_matrix(q)),model.predict(x),
           [model.score(x,y)]+weighted_scores,
           [fitted.n_subpopulation_,selected.shape[1],fitted.n_iter_,x.shape[1],int(math.comb(int(model.inlier_mask_.sum()),selected.shape[1])<=c['pop']),0],
           np.r_[fitted.coef_,fitted.intercept_,fitted.breakdown_],selected.ravel(order='F'),[1]]
   if c['prefit']:np.testing.assert_array_equal(before,base.predict(x))
   else:assert not hasattr(base,'coef_')
   expected.extend(fields);stages.append(dict(stage=stage,trials=model.n_trials_,fits=len(latest),inliers=int(model.inlier_mask_.sum())))
  except (ValueError,TypeError) as error:
   source_error=type(error).__name__+': '+str(error);break
 return records,expected,source_error,stages

def parse_trace(path):
 rows=iter(path.read_text().splitlines());records=[]
 for row in rows:
  kind,*values=row.split();records.append((kind,np.array(values,dtype=float)))
  if kind=='D':records.append(('ids',np.fromstring(next(rows),sep=' ')))
  if kind=='M':
   records.append(('inner',np.fromstring(next(rows),sep=' ')));records.append(('coefficients',np.fromstring(next(rows),sep=' ')))
 return records

def compare():
 assert sys.version_info[:3]==(3,13,3)
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 sklearn.set_config(enable_metadata_routing=False)
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==meta['sha256'] for p,meta in package['binaries'].items())
 report=dict(status='running',cases=[],guards=[],source={str(Path(p)):sha(p) for p in [theil_source.__file__,ransac_source.__file__]},
             fit_metadata_routing=False,weighted_score_metadata_routing=True,fields=0,outer_indices=0,inner_indices=0,trace_models=0,max_abs_error=0.,rtol=3e-8,atol=3e-8)
 def save():(OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 def check(a,e,label,exact=False):
  a=np.asarray(a).ravel();e=np.asarray(e).ravel();assert a.shape==e.shape,(label,a.shape,e.shape)
  if exact:np.testing.assert_array_equal(a,e,err_msg=str(label))
  else:
   np.testing.assert_allclose(a,e,rtol=report['rtol'],atol=report['atol'],err_msg=str(label),equal_nan=True)
   finite=np.isfinite(a)&np.isfinite(e)
   report['max_abs_error']=max(report['max_abs_error'],float(np.max(abs(a[finite]-e[finite]),initial=0)))
  report['fields']+=a.size
 configurations=[]
 for ds,rank,seed,intercept,profile,prefit,loss in itertools.product(range(3),[0,1],[0,42],[0,1],range(4),[0,1],range(3)):
  n,p=[(18,1),(24,2),(30,3)][ds]
  configurations.append(dict(ds=ds,rank=rank,seed=seed,intercept=intercept,profile=profile,prefit=prefit,loss=loss,storage=0,weighted=0,missing=0)|options(n,p,profile))
 guards=[]
 for name,change in [('missing_min',dict(missing=1)),('weighted',dict(weighted=1)),('csr_fit',dict(storage=1)),('csc_fit',dict(storage=2)),
                     ('joint_target',dict(rank=2)),('inner_subsample',dict(sub=25)),('no_trials',dict(trials=0)),('no_consensus',dict(threshold=0.,trials=2))]:
  guards.append((name,dict(ds=1,rank=0,seed=42,intercept=1,profile=0,prefit=0,loss=0,storage=0,weighted=0,missing=0)|options(24,2,0)|change))
 save()
 for case,(guard,c) in enumerate([(None,c) for c in configurations]+guards):
  x,y,w,q=arrays(c['ds'],c['rank']);n,p=x.shape
  records,expected,error,stages=oracle(x,y,w,q,c)
  data=OUT/'ransac.in';output=OUT/'ransac.out';trace=OUT/'ransac.trace'
  with data.open('w') as stream:
   keys=['rank','seed','intercept','profile','prefit','loss','sub','pop','iterations','minimum','threshold','trials','skips','probability','stopscore','storage','weighted','missing']
   stream.write(' '.join(map(str,[n,p]+[c[k] for k in keys]))+'\n')
   np.savetxt(stream,np.column_stack([x,y,w]),fmt='%.17g');np.savetxt(stream,q,fmt='%.17g')
  run=subprocess.run([binaries['reference_ransac_theil'],data,output,trace],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  actual_trace=parse_trace(trace)
  try:
   assert len(actual_trace)==len(records),(len(actual_trace),len(records))
   for j,((kind,a),(wanted,e)) in enumerate(zip(actual_trace,records)):
    assert kind==wanted,(j,kind,wanted)
    check(a,e,(case,c,kind,j),kind!='coefficients')
    if kind=='ids':report['outer_indices']+=len(a)
    if kind=='inner':report['inner_indices']+=len(a)
    if kind=='M':report['trace_models']+=1
   if error:
    assert run.returncode!=0 and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout and 'Fortran runtime error' not in run.stdout,run.stdout
   else:
    assert run.returncode==0,run.stdout
   rows=output.read_text().splitlines();assert len(rows)==len(expected),(len(rows),len(expected))
   for field,(row,e) in enumerate(zip(rows,expected)):
    check(np.fromstring(row,sep=' '),e,(case,c,'result',field),field%11 in [0,1,7,9,10])
  except Exception:
   (OUT/'failure.log').write_text(run.stdout);report.update(status='failed',failed_case=case,configuration=c,source_error=error);save();raise
  record=dict(configuration=c,status='rejected' if error else 'passed',source_error=error,stages=stages)
  if guard:
   assert error,('Source accepted guard',guard);record['guard']=guard;report['guards'].append(record)
  else:report['cases'].append(record)
  if (case+1)%96==0:save();print(f'{case+1} RANSAC/TheilSen configurations PASS',flush=True)
 assert len(configurations)==576 and all(sha(p)==h for p,h in package['inputs'].items())
 report.update(status='passed',configurations=len(configurations),accepted=sum(c['status']=='passed' for c in report['cases']),
               rejected=sum(c['status']=='rejected' for c in report['cases']),successful_outer_fits=sum(len(c['stages']) for c in report['cases']));save()
 print('RANSAC/TheilSen shared-stream oracle PASS',flush=True)
 return report

if __name__=='__main__':compare()
