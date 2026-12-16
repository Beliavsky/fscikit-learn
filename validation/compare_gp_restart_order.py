"""GP initial optimizer side effects before infinite restart-bound rejection."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import scipy,sklearn
from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel,RBF
from sklearn.gaussian_process import _gpr,_gpc
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
models=[(0,1,0),(0,1,1),(0,3,1),(1,2,0),(1,3,0),(1,4,0)]

def fixtures():
 number=0
 for model,bounds,restarts,selected,consume,evaluate in itertools.product(models,range(4),[0,1,3],range(3),range(2),range(2)):
  yield dict(family=model[0],targets=model[1],matrix=model[2],bounds=bounds,restarts=restarts,seed=[0,42,4294967295][number%3],cache=(number//3)%2,selected=selected,consume=consume,evaluate=evaluate,fixed=0,opt=1);number+=1
 for model,bounds,restarts,selected,opt in itertools.product(models,range(4),[0,2],range(3),[0,2]):
  yield dict(family=model[0],targets=model[1],matrix=model[2],bounds=bounds,restarts=restarts,seed=[0,42,4294967295][number%3],cache=(number//3)%2,selected=selected,consume=1,evaluate=1,fixed=0,opt=opt);number+=1
 for model,bounds,restarts,selected,opt in itertools.product(models,range(4),[0,2],range(3),[1,2]):
  yield dict(family=model[0],targets=model[1],matrix=model[2],bounds=bounds,restarts=restarts,seed=[0,42,4294967295][number%3],cache=(number//3)%2,selected=selected,consume=1,evaluate=1,fixed=1,opt=opt);number+=1

def reference(c):
 rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:rng.normal()
 expected={};calls=0
 def emit(prefix,key,a):expected[prefix+key]=np.asarray(a).ravel(order='F').tolist()
 def snapshot(prefix):
  a=np.random.RandomState(0);a.set_state(rng.get_state());b=np.random.RandomState(0);b.set_state(other.get_state())
  for j in range(1,6):
   emit(prefix,'rng'+str(j),[a.normal(),a.uniform(),float(a.randint(0,2**32,dtype=np.uint32))])
   emit(prefix,'other'+str(j),[b.normal(),b.uniform(),float(b.randint(0,2**32,dtype=np.uint32))])
 def optimizer(objective,point,bounds):
  nonlocal calls
  calls+=1;prefix=f'c{calls}_';draw=[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))] if c['consume'] else [0.,0.,0.]
  value=objective(point,eval_gradient=False) if c['evaluate'] else -17.
  emit(prefix,'initial',point);emit(prefix,'draw',draw);emit(prefix,'value',[value]);snapshot(prefix);return point.copy(),value
 lo=0. if c['bounds'] in [2,3] else .1;hi=np.inf if c['bounds'] in [1,3] else 2.
 kernel=ConstantKernel(1.2,'fixed' if c['fixed'] else (lo,hi))*RBF(.8,'fixed' if c['fixed'] else (lo,hi))
 x=np.empty((12,2));x[:,0]=np.arange(-5,7)/5;x[:,1]=np.cos(x[:,0]);y=np.column_stack([np.sin(1.3*x[:,0])+2,4*np.cos(.7*x[:,0])-3,np.full(12,5.)])
 labels=np.asarray([-7,11,23,41])[np.arange(12)%min(c['targets'],4)];state=[7,rng,other][c['selected']]
 kw=dict(kernel=kernel,n_restarts_optimizer=c['restarts'],random_state=state,optimizer=None if c['opt']==0 else optimizer if c['opt']==1 else 'fmin_l_bfgs_b')
 model=GaussianProcessRegressor(alpha=.04,n_targets=c['targets'],**kw) if c['family']==0 else GaussianProcessClassifier(n_jobs=1,multi_class='one_vs_one' if c['targets']==4 else 'one_vs_rest',**kw)
 error=None
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  try:model.fit(x,y[:,0] if c['targets']==1 and c['matrix']==0 else y[:,:c['targets']] if c['family']==0 else labels)
  except Exception as exc:error=type(exc).__name__+': '+str(exc)
 if error is None:snapshot('final_');emit('final_','calls',[calls])
 return expected,error,calls

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();binary=sha(a.executable);records=[];errors={};groups=0;ih=hashlib.sha256();oh=hashlib.sha256()
 for number,c in enumerate(fixtures()):
  text=' '.join(str(c[k]) for k in ['family','targets','matrix','bounds','restarts','seed','cache','selected','consume','evaluate','fixed','opt'])+'\n';ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],text=True,capture_output=True);actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())} if out.exists() else {};oh.update(out.read_bytes() if out.exists() else b'')
  expected,error,calls=reference(c);diff=[]
  should_reject=c['bounds']!=0 and c['restarts']>0 and c['fixed']==0 and c['opt']!=0
  if should_reject:
   if error is None or 'requires that all bounds are finite' not in error or run.returncode!=1 or 'optimizer restarts require finite bounds' not in run.stdout:diff.append('rejection')
   if c['opt']==1 and calls!=1:diff.append('Source callback count')
  elif error is not None or run.returncode!=0:diff.append('accepted case')
  if 'SIGFPE' in run.stderr or 'Fortran runtime error' in run.stderr:diff.append('unsafe exit')
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   want=np.asarray(expected[key]);got=actual[key];groups+=1
   if want.shape!=got.shape:diff.append(key);continue
   tail='_rng' in key or '_other' in key or key.endswith('_draw') or key.endswith('_calls')
   if not np.allclose(got,want,rtol=0 if tail else 3e-8,atol=0 if tail else 3e-8):diff.append(key)
   name=key.split('_',1)[1];errors[name]=max(errors.get(name,0),float(np.max(abs(got-want),initial=0)))
  records.append(dict(config=c,source_error=error,source_calls=calls,native_returncode=run.returncode,differences=diff))
  if diff:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number));dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_bytes(out.read_bytes() if out.exists() else b'');dest.with_suffix('.stderr').write_text(run.stderr);dest.with_suffix('.expected.json').write_text(json.dumps(expected,indent=2))
  if number%180==0:print(number+1,'GP restart-order configurations checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',configurations=len(records),accepted=sum(r['source_error'] is None for r in records),matching_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),callback_calls=sum(r['source_calls'] for r in records),groups=groups,records=records,failures=[i for i,r in enumerate(records) if r['differences']],max_absolute_errors=errors,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),source_sha256={str(p):sha(p) for p in [_gpr.__file__,_gpc.__file__]},native_sha256=binary,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'cases',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
