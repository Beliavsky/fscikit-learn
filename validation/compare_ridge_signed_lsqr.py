"""Signed LSQR Ridge fits, functional overloads and IEEE-state fixtures."""
from pathlib import Path
import io,itertools,json,os,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge,ridge_regression
OUT=Path(__file__).resolve().parents[1]/'validation/results/nested_target'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for api,storage,(rank,outputs),penalties,center,limit,kind in itertools.product(range(2),range(2),[(1,1),(2,1),(2,3)],range(2),range(2),[-1,1,5],range(3)):
  if api==1 and center:continue
  specs.append((api,storage,rank,outputs,penalties,center,limit,kind))
 entries=[];nan_values=0
 for spec in specs:
  api,storage,rank,outputs,penalties,center,limit,kind=spec;rng=np.random.RandomState(34117)
  x=rng.normal(size=(24,4));x[rng.uniform(size=x.shape)<.2]=0;y=rng.normal(size=(24,outputs));q=rng.normal(size=(7,4))
  w=(1+np.arange(24)%3).astype(float);w[::5]=0
  if kind==1:w[1::4]*=-.2
  if kind==2:w=-w
  alpha=np.linspace(.3,1.1,outputs) if penalties else np.array([.7]);penalty=alpha if penalties else alpha[0]
  features=csr_matrix(x) if storage else x;truth=y[:,0] if rank==1 else y
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   if api==0:
    model=Ridge(alpha=penalty,solver='lsqr',tol=1e-12,max_iter=None if limit<0 else limit,fit_intercept=bool(center)).fit(features,truth,sample_weight=w)
    coef=model.coef_;bias=np.broadcast_to(model.intercept_,(outputs,));iterations=model.n_iter_;prediction=model.predict(q)
   else:
    coef,iterations=ridge_regression(features,truth,penalty,solver='lsqr',tol=1e-12,max_iter=None if limit<0 else limit,sample_weight=w,return_n_iter=True)
    bias=np.zeros(outputs);prediction=q@np.asarray(coef).reshape(outputs,4).T
  entry=io.StringIO();entry.write(' '.join(map(str,spec))+'\n')
  def write(a):entry.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for a in [x,y,w,q,alpha]:write(a)
  for a in [coef,bias,iterations,prediction]:
   nan_values+=int(np.isnan(a).sum());entry.write(str(np.size(a))+'\n');write(a)
  entries.append(entry.getvalue())
 (OUT/'lsqr_reference.txt').write_text(str(len(specs))+'\n'+''.join(entries));s=dict(configurations=len(specs),groups=4*len(specs),nan_values=nan_values,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'lsqr_summary.json').write_text(json.dumps(s,indent=2)+'\n');return s
if __name__=='__main__':
 OUT.mkdir(exist_ok=True);print(oracle())
