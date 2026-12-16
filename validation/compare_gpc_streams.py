"""Borrowed binary GPC and serial OVR/OVO RandomState cloning against sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import scipy,sklearn
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel,RBF
from sklearn.gaussian_process import _gpc as source
import sklearn.multiclass as multiclass
from sklearn.utils.multiclass import _ovr_decision_function
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for number,(classes,mode,code,opt,seed) in enumerate(itertools.product([2,3,4],range(2),range(2),range(4),[0,42,4294967295])):
  yield dict(classes=classes,mode=mode,code=code,opt=opt,seed=seed,cache=number%2,restarts=number%3,warm=number%2,limit=3 if number%5==0 and opt!=2 else 100),[1,1,2,0,1,2]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();binary=sha(a.executable)
 records=[];maxerr={};checks=0;ih=hashlib.sha256();oh=hashlib.sha256();ties=[]
 x=np.empty((12,2));x[:,0]=np.arange(-5,7)/5;x[:,1]=np.cos(x[:,0]);query=np.empty((5,2));query[:,0]=np.arange(-2,3)/3;query[:,1]=np.cos(query[:,0])+.03
 for number,(c,ops) in enumerate(fixtures()):
  header=[len(ops),c['seed'],c['cache'],c['classes'],c['mode'],c['code'],c['opt'],c['restarts'],c['warm'],c['limit']]
  text=' '.join(map(str,header))+'\n'+'\n'.join(map(str,ops))+'\n';ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],text=True,capture_output=True);assert run.returncode==0,(c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes())
  rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
  if c['cache']:rng.normal()
  initial=[];callback_draws=[];endpoints=[];objective_values=[]
  def optimizer(objective,point,bounds):
   initial.append(point.copy())
   if c['opt']==3:callback_draws.append([rng.normal(),rng.uniform()])
   else:callback_draws.append([0.,0.])
   if c['opt']==2:
    result=minimize(objective,point,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=15000,maxfun=15000,gtol=1e-5,ftol=2.220446049250313e-9,maxls=20,maxcor=10));point=result.x;value=result.fun
   else:value=objective(point,eval_gradient=False)
   endpoints.append(point.copy());objective_values.append(value);return point.copy(),value
  kernel=ConstantKernel(1.2,'fixed' if c['code'] else (.05,3))*RBF(.8,'fixed' if c['code'] else (.05,3))
  model=GaussianProcessClassifier(kernel=kernel,optimizer=None if c['opt']==0 else optimizer,n_restarts_optimizer=c['restarts'],warm_start=bool(c['warm']),max_iter_predict=c['limit'],multi_class=['one_vs_rest','one_vs_one'][c['mode']],n_jobs=1,random_state=rng)
  labels=np.asarray([-7,11,23,41])[np.arange(12)%c['classes']];expected_keys=set();fail=[]
  def get(step,key):
   name=f'{step}_{key}';expected_keys.add(name);return actual[name]
  def close(step,key,want,tol=3e-8):
   nonlocal checks
   got=get(step,key);want=np.asarray(want).ravel(order='F');assert got.shape==want.shape,(c,step,key,got.shape,want.shape)
   if not np.allclose(got,want,rtol=tol,atol=tol):fail.append((step,key,float(np.max(abs(got-want),initial=0))))
   maxerr[key]=max(maxerr.get(key,0),float(np.max(abs(got-want),initial=0)));checks+=1;return got
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   for step,selected in enumerate(ops,1):
    model.random_state=[7,rng,other][selected];initial.clear();callback_draws.clear();endpoints.clear();objective_values.clear();model.fit(x,labels)
    children=[model.base_estimator_] if c['classes']==2 else model.base_estimator_.estimators_;channels=len(children);runs=len(initial)//channels;dimensions=kernel.n_dims
    starts=np.asarray(initial).reshape((channels,runs,dimensions)).transpose(1,2,0) if dimensions else np.empty((0,0,channels))
    points=np.asarray(endpoints).reshape((channels,runs,dimensions)).transpose(1,2,0) if dimensions else np.empty((0,0,channels))
    close(step,'initial',starts,1e-14);close(step,'calls',[len(initial) if c['opt'] in [1,3] else 0],0);close(step,'callback_draws',np.asarray(callback_draws if c['opt'] in [1,3] else []).reshape((-1,2)),0)
    if c['opt']==2 and dimensions:
     get(step,'points');get(step,'theta')
    else:
     close(step,'points',points,1e-14);close(step,'theta',np.column_stack([child.kernel_.theta for child in children]),1e-14)
    close(step,'values',np.asarray(objective_values).reshape((channels,runs)).T,1e-5 if c['opt']==2 else 3e-8)
    close(step,'likelihood',[model.log_marginal_likelihood_value_],1e-5 if c['opt']==2 else 3e-8)
    source_cross=[child.kernel_(child.X_train_,query) for child in children]
    source_means=np.column_stack([cross.T@(child.y_train_-child.pi_) for cross,child in zip(source_cross,children)])
    native_means=close(step,'head_means',source_means).reshape(source_means.shape,order='F')
    want=model.predict(query);got=get(step,'predictions');checks+=1
    if not np.array_equal(got,want):
     # Existing solver roundoff can switch a classification at a numerical tie.
     scores=model.predict_proba(query) if c['mode']==0 or c['classes']==2 else model.base_estimator_.decision_function(query)
     if scores.ndim==1:scores=np.column_stack([-scores,scores])
     for row in np.flatnonzero(got!=want):
      index=np.flatnonzero(model.classes_==got[row]);margin=float(np.max(scores[row])-scores[row,index[0]]) if len(index) else float('inf')
      certificate=None
      if c['mode']==1 and c['classes']>2:
       source_signs=source_means[row]>0;native_signs=native_means[row]>0;changed=np.flatnonzero(source_signs!=native_signs)
       bounds=np.array([64*np.finfo(float).eps*max(1.,np.sum(abs(cross[:,row]*(child.y_train_-child.pi_)))) for cross,child in zip(source_cross,children)])
       if len(changed) and np.all(abs(source_means[row,changed])<=bounds[changed]) and np.all(abs(native_means[row,changed])<=bounds[changed]):
        confidences=np.array([child.predict_proba(query[row:row+1])[:,1] for child in children]).T
        replay=_ovr_decision_function(native_signs[None,:],confidences,c['classes'])[0]
        native_index=int(np.flatnonzero(model.classes_==got[row])[0]);vote_gap=float(np.max(replay)-replay[native_index])
        if vote_gap<=3e-8:certificate=dict(changed_pairs=changed.tolist(),source_means=source_means[row,changed].tolist(),native_means=native_means[row,changed].tolist(),roundoff_bounds=bounds[changed].tolist(),source_voting_replay_margin=vote_gap)
      if certificate is not None or margin<=3e-8:ties.append(dict(workflow=number,step=step,row=int(row),source_label=int(want[row]),native_label=int(got[row]),class_score_margin=margin,pair_sign_certificate=certificate))
      else:fail.append((step,'predictions',margin))
    if c['mode']==0 or c['classes']==2:close(step,'proba',model.predict_proba(query),1e-4 if c['opt']==2 else 3e-8)
    for j in range(1,4):
     close(step,'tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))],0)
     close(step,'other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))],0)
  assert actual.keys()==expected_keys,(c,actual.keys()-expected_keys,expected_keys-actual.keys())
  records.append(dict(config=c,fits=len(ops),differences=fail))
  if fail:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number));dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_bytes(out.read_bytes())
  else:
   import stat
   for suffix in ['.in','.out']:
    old=a.report.with_name(a.report.stem+'_case_'+str(number)).with_suffix(suffix)
    if old.exists():
     assert old.resolve().parent==a.report.resolve().parent and not old.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;old.unlink()
  if number%30==0:print(number+1,'GPC stream workflows checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed_with_certified_ties' if ties else 'passed',workflows=len(records),fits=sum(r['fits'] for r in records),groups=checks,records=records,failures=[i for i,r in enumerate(records) if r['differences']],max_absolute_errors=maxerr,ties=ties,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),source_sha256={str(p):sha(p) for p in [source.__file__,multiclass.__file__,Path(sklearn.__file__).parent/'utils/multiclass.py']},native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),qualification='Existing L-BFGS-B trajectory policy: direct likelihood/objectives 1e-5 and probabilities 1e-4; callable/fixed fits 3e-8; initial points 1e-14, RNG/callback draws and counts exact. Binary borrows, serial multiclass clones per channel. Near-tie labels certified using independent Source class scores or pair means within scaled 64-epsilon bounds and the primary Source OVR voting function.')
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
