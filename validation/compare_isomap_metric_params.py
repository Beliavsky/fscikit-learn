"""Isomap typed metric parameters versus installed sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.manifold import Isomap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KernelCenterer
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def params(which,p):
 if which in [0,1,4,8]:return {'p':{0:1.,1:3.,4:.5,8:np.inf}[which]}
 if which in [2,3]:return dict(p=3. if which==2 else 1.,w=1+.25*np.arange(1,p+1))
 if which==5:return {'V':1+.25*np.arange(1,p+1)}
 if which==6:return {'VI':np.diag(1+.1*np.arange(1,p+1))}
 return {'V':np.diag(1/(1+.1*np.arange(1,p+1)))}
def last(m):
 while isinstance(m,Pipeline):m=m.steps[-1][1]
 return m
def score(m,x,y=None):return -float(last(m).n_components)
def cases():
 for dataset,metric,algorithm,storage,query,mode in itertools.product(range(2),range(9),range(4),range(2),range(2),range(2)):
  yield dict(dataset=dataset,metric=metric,algorithm=algorithm,storage=storage,query=query,mode=mode,family=0,path=0)
 for dataset,metric,algorithm,mode,family in itertools.product(range(2),[2,5,6],[0,1,3],range(2),[1,2]):
  yield dict(dataset=dataset,metric=metric,algorithm=algorithm,storage=0,query=0,mode=mode,family=family,path=1)
 for dataset,metric,algorithm,mode in itertools.product(range(2),[0,2,5,6],[0,1],range(2)):
  yield dict(dataset=dataset,metric=metric,algorithm=algorithm,storage=0,query=0,mode=mode,family=0,path=2)
 for dataset,family in itertools.product(range(2),[3,4]):
  yield dict(dataset=dataset,metric=0,algorithm=0,storage=0,query=0,mode=0,family=family,path=0)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert sklearn.__version__=='1.6.1'
 modules=['sklearn.manifold._isomap','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.model_selection._search','sklearn.pipeline']
 frozen={m.__file__:sha(m.__file__)for m in [importlib.import_module(n)for n in modules]};frozen.update({str(a.executable):sha(a.executable),__file__:sha(__file__)})
 data=np.random.RandomState(803);datasets=[data.normal(scale=.2,size=(18,3)),data.normal(scale=.2,size=(24,17))]
 inventory=list(cases());requests=[];accepted=[];expected=[];rejected=[];notes=0
 for number,c in enumerate(inventory):
  x=datasets[c['dataset']];q=x[:4]+.003;p=x.shape[1];metric=c['metric'];family=c['family']
  options=dict(n_neighbors=None if c['mode'] else 4,radius=1. if c['mode'] else None,n_components=2,eigen_solver='dense',path_method='D' if c['path']==1 else 'FW',metric='seuclidean' if metric==5 else 'mahalanobis' if metric in [6,7] else 'minkowski',metric_params=params(metric,p),neighbors_algorithm=['auto','brute','kd_tree','ball_tree'][c['algorithm']])
  model=Isomap(**options)
  if family in [1,4]:model=Pipeline([('map',model)])
  if family==2:model=Pipeline([('map',Pipeline([('map',model)]))])
  row=None;error=None
  try:
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always')
    if family>=3:
     prefix='' if family==3 else 'map__';grid={prefix+'metric_params':[params(0,p),params(2,p)],prefix+'n_components':[1,2]}
     search=GridSearchCV(model,grid,cv=3,scoring=score,error_score='raise') if family==3 else RandomizedSearchCV(model,grid,n_iter=3,random_state=31,cv=3,scoring=score,error_score='raise')
     search.fit(x.copy());model=search.best_estimator_
    else:model.fit(csr_matrix(x) if c['storage'] else x.copy())
    fitted=last(model)
    if c['path']==2:fitted.metric_params=params(2,p)
    z=model.transform(csr_matrix(q) if c['query'] else q.copy())
    centered=KernelCenterer().fit_transform(-.5*fitted.dist_matrix_**2)
    energies=[float(np.sum(centered**2)),float(np.sum(fitted.kernel_pca_.eigenvalues_**2))]
    row=[[int(fitted.n_features_in_),fitted.embedding_.shape[1],len(x),{'brute':1,'kd_tree':2,'ball_tree':3}[fitted.nbrs_._fit_method]],fitted.dist_matrix_.ravel(order='F').tolist(),fitted.embedding_.ravel(order='F').tolist(),z.ravel(order='F').tolist(),[float(fitted.reconstruction_error())],energies,fitted.kernel_pca_.eigenvalues_.tolist()]
    row+=([search.cv_results_['mean_test_score'].tolist(),search.cv_results_['rank_test_score'].tolist(),[int(search.best_index_),float(search.best_score_)]] if family>=3 else [[],[],[]])
  except (ValueError,TypeError)as e:error=dict(type=type(e).__name__,message=str(e))
  notes+=len(caught)
  header=[len(x),p,len(q),family,c['storage'],c['query'],metric,c['mode'],c['path'],c['algorithm']]
  payload=' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in r)for r in np.vstack([x,q]))+'\n'
  if error is None:requests.append(payload);expected.append(row);accepted.append(c)
  else:rejected.append((payload,c,error))
  if (number+1)%128==0:print('Prepared parameterized Isomap',number+1,flush=True)
 request=''.join(requests);run=subprocess.run([str(a.executable)],input=request,capture_output=True,text=True)
 a.report.with_suffix('.stderr.log').write_text(run.stderr)
 if run.returncode:
  index=min(len(run.stdout.splitlines())//10,len(accepted)-1)
  a.report.with_suffix('.failure.json').write_text(json.dumps(dict(index=index,case=accepted[index]),indent=2))
  a.report.with_suffix('.failure_input.txt').write_text(requests[index])
  a.report.with_suffix('.stdout.log').write_text(run.stdout)
  raise AssertionError((accepted[index],run.returncode,run.stdout[-1000:],run.stderr[-3000:]))
 lines=iter(run.stdout.splitlines());differences=[];raw=[];groups=0
 for c,want in zip(accepted,expected):
  rows=[np.fromstring(next(lines),sep=' ')for _ in want];groups+=len(want)
  for field in [0,1,4,5,6,7,8,9]:
   got=rows[field];w=want[field];same=got.shape==(len(w),) and (np.allclose(got,w,rtol=3e-7,atol=3e-8,equal_nan=True) if field in [1,4,5,6] else np.array_equal(got,w))
   if not same:differences.append(dict(c,field=field,actual=got.tolist(),expected=w))
  n=want[0][2];d=want[0][1];A=rows[2].reshape(n,d,order='F');B=np.asarray(want[2]).reshape(n,d,order='F');Q=rows[3].reshape(4,d,order='F');R=np.asarray(want[3]).reshape(4,d,order='F')
  for field,got,w in [('embedding_gram',A@A.T,B@B.T),('query_gram',Q@Q.T,R@R.T),('cross_gram',A@Q.T,B@R.T)]:
   if not np.allclose(got,w,rtol=3e-7,atol=3e-8):differences.append(dict(c,field=field,max_error=float(np.max(abs(got-w)))))
  if not np.allclose(A,B,rtol=3e-7,atol=3e-8)or not np.allclose(Q,R,rtol=3e-7,atol=3e-8):raw.append(c)
 assert next(lines,None)is None
 paired=[]
 for number,(payload,c,error)in enumerate(rejected):
  failure=subprocess.run([str(a.executable)],input=payload,capture_output=True,text=True);output=failure.stdout+failure.stderr
  if not(failure.returncode and 'fscikit-learn:' in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error'])):differences.append(dict(c,field='rejection',source=error,native_returncode=failure.returncode,native_output=output[-2000:]))
  paired.append(dict(case=c,source_error=error,native_returncode=failure.returncode,native_output=output))
  if (number+1)%128==0:print('Checked Isomap rejections',number+1,flush=True)
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='failed' if differences else 'passed',configurations=len(inventory),accepted=len(accepted),matching_rejections=sum(v['native_returncode']!=0 for v in paired),groups=groups,differences=differences,raw_coordinate_differences=raw,rejections=paired,inventory=inventory,source_warnings=notes,inputs=frozen,input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest()),indent=2)+'\n')
 assert not differences,[(d.get('metric'),d.get('algorithm'),d.get('storage'),d.get('query'),d['field'])for d in differences[:20]]
 print(len(inventory),'Isomap parameter configurations;',len(accepted),'accepted;',len(paired),'paired rejections;',len(raw),'coordinate differing cases PASS',flush=True)
if __name__=='__main__':main()
