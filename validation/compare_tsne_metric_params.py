"""sklearn 1.6.1 t-SNE exact/BH typed metric parameters and composition."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def params(which,p):
 if which in [0,1,2,5,6]:return {'p':{0:1.,1:2.,2:3.,5:.5,6:np.inf}[which]}
 if which in [3,4]:return dict(p=3. if which==3 else 1.,w=1+.25*np.arange(1,p+1))
 if which==7:return {'V':1+.25*np.arange(1,p+1)}
 if which==8:return {'VI':np.diag(1+.1*np.arange(1,p+1))}
 return {'V':np.diag(1/(1+.1*np.arange(1,p+1)))}
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -float(last(m).n_components)
def cases():
 for dataset,metric,storage,method in itertools.product(range(2),range(10),range(2),range(2)):
  yield dict(dataset=dataset,metric=metric,storage=storage,method=method,family=0,control=0)
 for dataset,metric,method,family in itertools.product(range(2),[1,3,7,8],range(2),[1,2]):
  yield dict(dataset=dataset,metric=metric,storage=0,method=method,family=family,control=0)
 for dataset,metric,method in itertools.product(range(2),[0,2,3,7,8],range(2)):
  yield dict(dataset=dataset,metric=metric,storage=0,method=method,family=0,control=1)
 for dataset,family,method in itertools.product(range(2),[3,4],range(2)):
  yield dict(dataset=dataset,metric=1,storage=0,method=method,family=family,control=0)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._t_sne','sklearn.metrics.pairwise','sklearn.neighbors._base','sklearn.pipeline','sklearn.model_selection._search']
 frozen={m.__file__:sha(m.__file__)for m in [importlib.import_module(n)for n in modules]};frozen.update({str(a.executable):sha(a.executable),__file__:sha(__file__)})
 data=np.random.RandomState(791);datasets=[data.normal(scale=.2,size=(18,3)),data.normal(scale=.2,size=(42,17))]
 inventory=list(cases());requests=[];accepted=[];expected=[];rejected=[];notes=0
 for number,c in enumerate(inventory):
  x=datasets[c['dataset']];p=x.shape[1];metric=c['metric'];family=c['family']
  options=dict(n_components=2,perplexity=2.5,early_exaggeration=1.,learning_rate=.1,min_grad_norm=0. if c['control'] else 1.,max_iter=300,init='random',random_state=42,method=['exact','barnes_hut'][c['method']],metric='seuclidean' if metric==7 else 'mahalanobis' if metric in [8,9] else 'minkowski',metric_params=params(metric,p),n_jobs=1)
  model=TSNE(**options)
  if family in [1,4]:model=Pipeline([('tsne',model)])
  if family==2:model=Pipeline([('tsne',Pipeline([('tsne',model)]))])
  row=None;error=None
  try:
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always')
    if family>=3:
     prefix='' if family==3 else 'tsne__';grid={prefix+'metric_params':[params(1,p),params(3,p)],prefix+'n_components':[1,2]}
     search=GridSearchCV(model,grid,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,grid,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
     search.fit(x.copy());model=search.best_estimator_
    else:model.fit_transform(csr_matrix(x) if c['storage'] else x.copy())
    fitted=last(model);row=[[int(fitted.n_features_in_),int(fitted.n_iter_),int(fitted.n_components)],[float(fitted.kl_divergence_),float(fitted.learning_rate_)],fitted.embedding_.ravel(order='F').tolist()]
    row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]])
  except (ValueError,TypeError)as e:error=dict(type=type(e).__name__,message=str(e))
  notes+=len(caught)
  header=[len(x),p,family,c['storage'],metric,c['method'],c['control']]
  payload=' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in r)for r in x)+'\n'
  if error is None:requests.append(payload);accepted.append(c);expected.append(row)
  else:rejected.append((payload,c,error))
  if (number+1)%32==0:print('Prepared typed t-SNE',number+1,flush=True)
 request=''.join(requests);run=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr)
 if run.returncode:
  index=min(len(run.stdout.splitlines())//6,len(accepted)-1);a.report.with_suffix('.failure.json').write_text(json.dumps(accepted[index],indent=2));a.report.with_suffix('.failure_input.txt').write_text(requests[index])
  raise AssertionError((accepted[index],run.returncode,run.stdout[-1000:],run.stderr[-2500:]))
 lines=iter(run.stdout.splitlines());differences=[];groups=0
 for c,want in zip(accepted,expected):
  for field,w in enumerate(want):
   got=np.fromstring(next(lines),sep=' ');groups+=1
   same=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-8,atol=3e-8,equal_nan=True) if field in [1,2] else np.array_equal(got,w))
   if not same:differences.append(dict(c,field=field,actual=got.tolist(),expected=w))
 assert next(lines,None)is None
 pairs=[]
 for payload,c,error in rejected:
  fail=subprocess.run([str(a.executable)],input=payload,capture_output=True,text=True);output=fail.stdout+fail.stderr
  same=fail.returncode and 'fscikit-learn:' in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  if not same:differences.append(dict(c,field='rejection',native_returncode=fail.returncode,native_output=output,source=error))
  pairs.append(dict(case=c,source_error=error,native_returncode=fail.returncode,native_output=output))
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),accepted=len(accepted),matching_rejections=len(pairs),groups=groups,full_trajectory_cases=sum(c['control'] for c in accepted),differences=differences,rejections=pairs,inventory=inventory,source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d['dataset'],d['metric'],d['method'],d['storage'],d['family'],d['field'])for d in differences[:20]]
 print(len(inventory),'typed t-SNE configurations;',len(accepted),'accepted;',len(pairs),'matching rejections PASS',flush=True)
if __name__=='__main__':main()
