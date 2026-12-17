"""Actual sklearn 1.6.1 TheilSen column-target and sparse-query oracle."""
from pathlib import Path
import hashlib,itertools,json,os,subprocess,sys,warnings
from unittest.mock import patch
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix,_sparsetools
from scipy.linalg import _flapack
from sklearn.linear_model import TheilSenRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import clone
import sklearn.linear_model._theil_sen as source
import sklearn.linear_model._base as prediction_source
import build_theil_storage as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def query(base,layout,variant):
 if not layout:return base.copy()
 m,p=base.shape;outer=m if layout==1 else p
 data=[];indices=[];pointer=[0]
 for j in range(outer):
  width=p if layout==1 else m
  # Preserve empty rows/columns, explicit zeros, unsorted indices and duplicates.
  for i in range(width-1,-1,-1):
   row,col=(j,i) if layout==1 else (i,j)
   if variant==2 and (row==0 or col==p-1):continue
   value=base[row,col]
   if variant in (1,3):
    data.extend([value/2,value/2,0.]);indices.extend([i,i,i])
   elif value!=0 or variant==2:data.append(value);indices.append(i)
  pointer.append(len(data))
 cls=csr_matrix if layout==1 else csc_matrix
 value=cls((np.array(data),np.array(indices,dtype=np.int32),np.array(pointer,dtype=np.int32)),shape=base.shape)
 if variant==3:
  # SciPy accepts finite inactive capacity, while finite checks inspect all data.
  value.data=np.r_[value.data,17.,-21.]
  value.indices=np.r_[value.indices,0,0].astype(np.int32)
 return value

def compare():
 assert sys.version_info[:3]==(3,13,3)
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 report=dict(status='running',versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
             source={str(Path(p)):sha(p) for p in [source.__file__,prediction_source.__file__,_sparsetools.__file__,_flapack.__file__]},cases=[],guards=[],fields=0,
             exact_indices=0,exact_rng=0,max_abs_error=0.,rtol=2e-7,atol=2e-7)
 def save():(OUT/'storage_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 def check(a,e,label,exact=False):
  a=np.asarray(a).ravel();e=np.asarray(e).ravel()
  assert a.shape==e.shape,(label,a.shape,e.shape)
  if exact:np.testing.assert_array_equal(a,e,err_msg=str(label))
  else:
   np.testing.assert_allclose(a,e,rtol=(1e-14 if label[-1]==6 else report['rtol']),atol=(1e-14 if label[-1]==6 else report['atol']),err_msg=str(label))
   report['max_abs_error']=max(report['max_abs_error'],float(np.max(np.abs(a-e),initial=0)))
  report['fields']+=a.size
 save();cases=[]
 for ds,kind,layout,mode,seed,intercept,variant in itertools.product(range(4),range(4),range(3),range(2),(7,42),(False,True),range(4)):
  if kind>=2 and (mode or layout==2):continue
  cases.append((ds,kind,layout,mode,seed,intercept,variant))
 for case,config in enumerate(cases):
  ds,kind,layout,mode,seed,intercept,variant=config;n,p=[(7,1),(12,2),(21,3),(3,5)][ds];m=9
  random=np.random.RandomState(808+ds);x=random.normal(size=(n,p));y=.7+x@np.linspace(.3,1.2,p)+random.normal(scale=.1,size=n)
  if n>4:y[:2]+=[6,-4]
  base=random.normal(size=(m,p));base[abs(base)<.35]=0;target=.7+base@np.linspace(.3,1.2,p)+random.normal(scale=.2,size=m)
  weight=np.arange(m)%4
  if variant==2:target[:]=3.
  if variant==3:weight=np.where(np.arange(m)%4==0,-.2,1.)
  q=query(base,layout,variant)
  before=None if layout==0 else (q.data.copy(),q.indices.copy(),q.indptr.copy())
  sub=0 if variant%2==0 else (p+2 if n>=p+2 else n)
  state=np.random.RandomState(seed);state.normal();state.uniform()
  estimator=TheilSenRegressor(fit_intercept=intercept,random_state=state if mode else seed,n_subsamples=sub or None,
                             max_subpopulation=13,tol=1e-6,n_jobs=1)
  if kind>=2:estimator=Pipeline([('model',estimator)])
  data=OUT/'storage.in';output=OUT/'storage.out'
  with data.open('w') as stream:
   stream.write(f'{n} {p} {m} {kind} {layout} {mode} {seed} {int(intercept)} {sub} 13\n')
   np.savetxt(stream,np.column_stack([x,y]),fmt='%.17g');np.savetxt(stream,np.column_stack([target,weight]),fmt='%.17g')
   if layout==0:np.savetxt(stream,q,fmt='%.17g')
   else:
    stream.write(str(len(q.data))+'\n')
    for values in [q.indptr+1,q.indices+1,q.data]:stream.write(' '.join(format(float(v),'.17g') for v in values)+'\n')
  with (OUT/'storage_driver.log').open('w') as log:
   process=subprocess.run([binaries['reference_theil_storage'],data,output],stdout=log,stderr=subprocess.STDOUT)
  assert process.returncode==0,(case,config,(OUT/'storage_driver.log').read_text())
  rows=iter(output.read_text().splitlines())
  for stage in (1,2):
   column=bool(kind%2) if stage==1 else not bool(kind%2);seen=[];original=source._lstsq
   def capture(X,y,indices,fit_intercept):
    seen.append(np.array(indices,copy=True));return original(X,y,indices,fit_intercept)
   with warnings.catch_warnings(),patch.object(source,'_lstsq',capture):
    warnings.simplefilter('ignore');estimator.fit(x,y[:,None] if column else y)
    pred=estimator.predict(q)
    scores=[estimator.score(q,target),estimator.score(q,target,sample_weight=weight),
            estimator.score(q,target[:,None]),estimator.score(q,target[:,None],sample_weight=weight)]
   leaf=estimator if kind<2 else estimator.steps[-1][1];selected=np.vstack(seen)+1
   probe=np.random.RandomState();probe.set_state(state.get_state())
   raw=probe.randint(0,2**32,size=16,dtype=np.uint32).astype(float);normal=probe.normal(size=2)
   expected=[[leaf.n_subpopulation_,selected.shape[1],leaf.n_iter_,p,1,0],np.r_[leaf.coef_,leaf.intercept_,leaf.breakdown_],
             selected.ravel(order='F'),pred,scores,raw,normal,[1],pred]
   try:
    for field,want in enumerate(expected):
     actual=np.fromstring(next(rows),sep=' ')
     check(actual,want,(case,config,stage,field),field in (0,2,5,7))
     if field==2:report['exact_indices']+=len(actual)
     if field==5:report['exact_rng']+=len(actual)
    if before is not None:
     for actual,want in zip([q.data,q.indices,q.indptr],before):np.testing.assert_array_equal(actual,want)
   except Exception:
    report.update(status='failed',failed_case=case,configuration=config,stage=stage);save();raise
  assert next(rows,None) is None
  report['cases'].append(dict(configuration=config,fits=2))
  if (case+1)%128==0:save();print(f'{case+1} TheilSen storage workflows PASS',flush=True)
 # Actual Source/native error contracts. The native suite has already passed normally.
 x=np.arange(36,dtype=float).reshape(18,2);y=np.sin(np.arange(18));w=np.ones(18)
 fitted=TheilSenRegressor(random_state=42,max_subpopulation=13).fit(x,y)
 def invalid_sparse(layout,tail=False,infinite=False):
  q=(csr_matrix if layout==1 else csc_matrix)(x)
  bad=np.inf if infinite else np.nan
  if tail:q.data=np.r_[q.data,bad];q.indices=np.r_[q.indices,0].astype(np.int32)
  else:q.data[0]=bad
  return q
 actions={
  'joint_fit':lambda:clone(fitted).fit(x,np.column_stack([y,y])),
  'joint_score':lambda:fitted.score(csr_matrix(x),np.column_stack([y,y])),
  'weighted_fit':lambda:clone(fitted).fit(x,y[:,None],sample_weight=w),
  'sparse_fit':lambda:clone(fitted).fit(csr_matrix(x),y),
  'nan_csr':lambda:fitted.predict(invalid_sparse(1)),
  'inf_csc':lambda:fitted.predict(invalid_sparse(2,infinite=True)),
  'nan_tail_csr':lambda:fitted.predict(invalid_sparse(1,tail=True)),
  'inf_tail_csc':lambda:fitted.predict(invalid_sparse(2,tail=True,infinite=True)),
  'width':lambda:fitted.predict(csr_matrix(np.ones((18,3)))),
  'unfitted':lambda:clone(fitted).predict(csc_matrix(x)),
  'weights':lambda:fitted.score(csr_matrix(x),y,sample_weight=w[:17])}
 for name,action in actions.items():
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');action()
  except (TypeError,ValueError) as error:message=type(error).__name__+': '+str(error)
  else:raise AssertionError(('Source accepted guard',name))
  run=subprocess.run([binaries['test_theil_storage'],name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  (OUT/(name+'.log')).write_text(run.stdout)
  assert run.returncode!=0 and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout and 'Fortran runtime error' not in run.stdout,(name,run.stdout)
  report['guards'].append(dict(mode=name,source_error=message,returncode=run.returncode))
 assert all(sha(p)==h for p,h in package['inputs'].items())
 report.update(status='passed',workflows=len(cases),fits=2*len(cases));save()
 print('TheilSen column/CSR/CSC oracle PASS',flush=True)
 return report

if __name__=='__main__':compare()
