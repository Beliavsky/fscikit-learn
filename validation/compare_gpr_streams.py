"""GPR borrowed streams: actual sklearn fits/samples, basis-invariant draws and tails."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn,scipy
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from sklearn.gaussian_process import _gpr as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for number,(q,matrix,code,opt,seed) in enumerate(itertools.product([1,3],[0,1],range(4),range(4),[0,42,4294967295])):
  if q==3 and matrix==0:continue
  ops=[(2,3,3,1),(1,0,3,1),(2,5,4,1),(3 if q==1 else 2,1,1,2),(2,0,3,1),(1,0,3,2),(4,1,3,1),(2,4,3,0),(1,0,3,0),(2,3,3,1),(1,0,3,1),(2,2,5,1)]
  yield dict(targets=q,matrix=matrix,code=code,opt=opt,seed=seed,cache=number%2,restarts=[0,1,3][number%3],normalize=number%2),ops

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();binary=sha(a.executable)
 records=[];maxerr={};checks=0;draw_groups=0;ih=hashlib.sha256();oh=hashlib.sha256()
 x=np.empty((9,2));x[:,0]=np.arange(-4,5)/4;x[:,1]=np.cos(x[:,0]);y=np.column_stack([np.sin(1.3*x[:,0])+2,4*np.cos(.7*x[:,0])-3,np.full(9,5.)])
 query=np.empty((5,2));query[:,0]=np.arange(-2,3)/3;query[:,1]=np.cos(query[:,0])+.03
 for number,(c,ops) in enumerate(fixtures()):
  header=[len(ops),c['seed'],c['cache'],c['targets'],c['matrix'],c['code'],c['restarts'],c['opt'],c['normalize']]
  text=' '.join(map(str,header))+'\n'+''.join(' '.join(map(str,op))+'\n' for op in ops);ih.update(text.encode())
  inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],text=True,capture_output=True)
  assert run.returncode==0,(c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes())
  rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
  if c['cache']:rng.normal()
  fixed=c['code']!=0
  kernel=ConstantKernel(1.2,'fixed' if fixed else (.05,3))*RBF(.8,'fixed' if fixed else (.05,3))+WhiteKernel(.07,'fixed' if fixed else (.05,3))
  if c['code']==2:kernel=WhiteKernel(.2,'fixed')
  if c['code']==3:kernel=ConstantKernel(0.,'fixed')
  initial=[];callback_draws=[]
  def optimizer(objective,point,bounds):
   initial.append(point.copy());callback_draws.append([rng.normal(),rng.uniform()] if c['opt']==3 else [0.,0.])
   return point.copy(),objective(point,eval_gradient=False)
  model=GaussianProcessRegressor(kernel=kernel,alpha=.04,n_targets=c['targets'],n_restarts_optimizer=c['restarts'],normalize_y=bool(c['normalize']),optimizer=None if c['opt']==0 else 'fmin_l_bfgs_b' if c['opt']==2 else optimizer,random_state=rng)
  expected_keys=set();fail=[]
  def get(step,key):
   name=f'{step}_{key}';expected_keys.add(name);return actual[name]
  def close(step,key,want,tol=3e-8):
   nonlocal checks
   got=get(step,key);want=np.asarray(want).ravel(order='F');assert got.shape==want.shape,(c,step,key,got.shape,want.shape)
   good=np.allclose(got,want,rtol=tol,atol=tol,equal_nan=True)
   maxerr[key]=max(maxerr.get(key,0),float(np.max(abs(got-want),initial=0)))
   if not good:fail.append((step,key,float(np.max(abs(got-want),initial=0))))
   checks+=1;return got
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   for step,(op,draws,m,selected) in enumerate(ops,1):
    state=[7,rng,other][selected];model.random_state=state;initial.clear();callback_draws.clear();before=np.random.RandomState()
    if op==1:
     model.fit(x,y[:,0] if c['targets']==1 and c['matrix']==0 else y[:,:c['targets']])
     tolerance=3e-3 if c['opt']==2 and not fixed else 3e-8
     native_theta=get(step,'theta');checks+=1
     if c['opt']!=2 or fixed:close(step,'theta',model.kernel_.theta)
     # Every native endpoint is independently evaluated in the Source likelihood.
     native_points=get(step,'points').reshape((-1,model.kernel_.n_dims),order='F') if model.kernel_.n_dims else get(step,'points').reshape((0,0))
     expected_values=np.array([-model.log_marginal_likelihood(point) for point in native_points])
     close(step,'values',expected_values,3e-8)
     close(step,'likelihood',model.log_marginal_likelihood_value_,3e-6 if c['opt']==2 else 3e-8)
     close(step,'calls',[len(initial)],0);close(step,'initial',np.asarray(initial).reshape((-1,3)))
     close(step,'callback_draws',np.asarray(callback_draws).reshape((-1,2)),1e-14)
     if c['opt']!=2 or fixed:close(step,'points',initial)
    else:
     tolerance=3e-3 if c['opt']==2 and not fixed and hasattr(model,'X_train_') else 3e-8
     sampling=rng if op==4 else np.random.RandomState(state) if isinstance(state,int) else state
     before.set_state(sampling.get_state());source_samples=model.sample_y(query[:m],n_samples=draws,random_state=sampling)
     samples=get(step,'samples').reshape((m,c['targets'],draws),order='F')
     mean_native=actual[f'{step}_mean'].reshape((m,c['targets']),order='F');cov_native=actual[f'{step}_cov'].reshape((m,m,c['targets']),order='F')
     for target in range(c['targets']):
      z=before.normal(size=(draws,m)).T
      _,singular,vh=np.linalg.svd(cov_native[:,:,target]);rank=int(np.sum(singular>1e-9*singular.max(initial=0)))
      residual=samples[:,target,:]-mean_native[:,target,None]
      white=(vh[:rank]@residual)/np.sqrt(singular[:rank,None]) if rank else np.zeros((0,draws))
      assert np.allclose(white.T@white,z[:rank].T@z[:rank],rtol=1e-5,atol=1e-5),(c,step,'seeded Gaussian Gram')
      null=vh[rank:]@residual;bound=10*np.sqrt(np.sum(singular[rank:])+np.finfo(float).eps*np.linalg.norm(cov_native[:,:,target],2))*max(1.,np.linalg.norm(z))+5e-8
      assert np.max(abs(null),initial=0)<=bound,(c,step,'covariance range')
      draw_groups+=2
     if m==1:close(step,'samples',source_samples,3e-3 if c['opt']==2 and not fixed else 3e-8)
    mean,cov=model.predict(query[:m],return_cov=True);close(step,'mean',mean,tolerance);close(step,'cov',cov,tolerance)
    for j in range(1,4):
     close(step,'tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))],0)
     close(step,'other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))],0)
  assert actual.keys()==expected_keys,(c,actual.keys()-expected_keys,expected_keys-actual.keys())
  records.append(dict(config=c,operations=len(ops),differences=fail))
  if fail:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number));dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_bytes(out.read_bytes())
  if number%60==0:print(number+1,'GPR stream workflows checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),operations=sum(r['operations'] for r in records),groups=checks,gaussian_law_groups=draw_groups,records=records,failures=[i for i,r in enumerate(records) if r['differences']],max_absolute_errors=maxerr,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),source_sha256=sha(source.__file__),native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),sampling_qualification='Native SVD basis may differ; draws certified by seeded whitened Gram, covariance range, actual Source sampling tails and scalar-query equality.',optimization_qualification='Existing L-BFGS-B trajectory differences: Source likelihood checked at every native endpoint; direct likelihood 3e-6 and moments/scalar samples 3e-3. Identity/consuming callbacks use 3e-8; RNG and metadata exact.')
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
