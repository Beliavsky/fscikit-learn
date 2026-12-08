"""Signed Ridge solver acceptance, nonfinite results and IEEE-state fixtures."""
from pathlib import Path
import hashlib,io,itertools,json,os,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge,ridge_regression
OUT=Path(__file__).resolve().parents[1]/'validation/results/ridge_signed_solvers'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for api,storage,(rank,outputs),penalties,center,limit,kind,solver in itertools.product(range(2),range(2),[(1,1),(2,1),(2,3)],range(2),range(2),[-1,1,5],range(3),['auto','svd','cholesky','sparse_cg','lsqr','lbfgs','sag','saga']):
  if api==1 and center:continue
  for positive in ([0,1] if solver=='auto' else [int(solver=='lbfgs')]):specs.append((24,4,api,storage,rank,outputs,penalties,center,limit,kind,positive,solver))
 for api,(rank,outputs),center,kind,(solver,positive) in itertools.product(range(2),[(1,1),(2,3)],range(2),[1,2],[('auto',0),('auto',1),('sparse_cg',0),('lsqr',0),('lbfgs',1)]):
  if api==1 and center:continue
  specs.append((4,24,api,1,rank,outputs,1,center,5,kind,positive,solver))
 accepted=[];rejected=[];nan_values=0;infinite_values=0;acceptance={};notes=set()
 for number,spec in enumerate(specs,1):
  rows,columns,api,storage,rank,outputs,penalties,center,limit,kind,positive,solver=spec;rng=np.random.RandomState(35117)
  x=rng.normal(size=(rows,columns));x[rng.uniform(size=x.shape)<.2]=0
  if storage:x[:,1]=0
  if columns>rows:x[:,1:-1]=0
  y=rng.normal(size=(rows,outputs));q=rng.normal(size=(7,columns))
  w=(1+np.arange(rows)%3).astype(float);w[::5]=0
  if kind==1:w[1::4]*=-.2
  if kind==2:w=-w
  alpha=np.linspace(.3,1.1,outputs) if penalties else np.array([.7]);penalty=alpha if penalties else alpha[0]
  features=csr_matrix(x) if storage else x;truth=y[:,0] if rank==1 else y;error=None
  with warnings.catch_warnings(record=True) as caught,np.errstate(all='ignore'):
   warnings.simplefilter('always')
   try:
    if api==0:
     model=Ridge(alpha=penalty,solver=solver,tol=1e-8,max_iter=None if limit<0 else limit,fit_intercept=bool(center),positive=bool(positive),random_state=17).fit(features,truth,sample_weight=w)
     coef=model.coef_;bias=np.broadcast_to(model.intercept_,(outputs,));iterations=model.n_iter_;prediction=model.predict(q)
    else:
     coef,iterations=ridge_regression(features,truth,penalty,solver=solver,tol=1e-8,max_iter=None if limit<0 else limit,sample_weight=w,return_n_iter=True,positive=bool(positive),random_state=17)
     bias=np.zeros(outputs);prediction=q@np.asarray(coef).reshape(outputs,columns).T
   except (ValueError,TypeError,np.linalg.LinAlgError) as e:error=type(e).__name__+': '+str(e)
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  entry=io.StringIO();entry.write(' '.join(map(str,[rows,columns,api,storage,rank,outputs,penalties,center,limit,kind,positive,int(error is None)]))+'\n'+solver+'\n')
  def write(a):entry.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for a in [x,y,w,q,alpha]:write(a)
  if error is None:
   if iterations is None:iterations=np.full(outputs,-1)
   for a in [coef,bias,iterations,prediction]:
    nan_values+=int(np.isnan(a).sum());infinite_values+=int(np.isinf(a).sum());entry.write(str(np.size(a))+'\n');write(a)
   accepted.append(entry.getvalue());acceptance[solver]=acceptance.get(solver,0)+1
  else:
   path=OUT/f'rejected_{number}.txt';path.write_text('1\n'+entry.getvalue());rejected.append(dict(case=number,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),message=error))
  if number%500==0:print('signed Ridge Source',number,'/',len(specs),flush=True)
 (OUT/'reference.txt').write_text(str(len(accepted))+'\n'+''.join(accepted));s=dict(configurations=len(specs),accepted=len(accepted),groups=4*len(accepted),rejected=rejected,nan_values=nan_values,infinite_values=infinite_values,accepted_by_solver=acceptance,warnings=sorted(notes),versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(s,indent=2)+'\n');return s
if __name__=='__main__':
 OUT.mkdir(exist_ok=True);s=oracle();print('signed Ridge oracle complete',s['configurations'],s['accepted'],len(s['rejected']),s['nan_values'],s['infinite_values'])
