"""Callable GPR/GPC optimizers: objective traces, restarts, caches and returned minima."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel,RBF


def configurations():
 for family in range(2):
  for which,restarts,seed,warm,mode in itertools.product(range(3),[0,2],[0,17],range(2),range(8)):
   variants=[(1,2,0,100),(2,2,0,100)] if family==0 else [(1,k,shape,limit) for k,shape,limit in itertools.product([2,3],range(2),[2,100]) if k!=2 or shape==0]
   for outputs,k,shape,limit in variants:yield dict(family=family,which=which,restarts=restarts,seed=seed,warm=warm,mode=mode,outputs=outputs,k=k,shape=shape,limit=limit)


def arrays(c):
 rng=np.random.RandomState(43);x=rng.normal(scale=.4,size=(8,2));query=rng.normal(scale=.4,size=(4,2))
 target=np.column_stack([np.sin(x[:,0])+.2*x[:,1],np.cos(x[:,1])-.1*x[:,0]])[:,:c['outputs']]
 labels=np.resize([-7,11,4][:c['k']],8)
 return x,target,query,labels


def source(c):
 x,y,query,labels=arrays(c);bounds='fixed' if c['which']==2 else (.5,1.5)
 kernel=ConstantKernel(1.1,bounds)*RBF([.8,1.2] if c['which']==1 else .8,bounds)
 runs=[];evaluations=[]
 def optimizer(objective,initial_theta,bounds):
  initial=initial_theta.copy();point=initial.copy();number=len(runs)+1
  def evaluate(point,gradient_requested):
   if gradient_requested:value,gradient=objective(point,eval_gradient=True)
   else:value=objective(point,eval_gradient=False);gradient=np.zeros_like(point)
   evaluations.append(dict(theta=point.tolist(),value=float(value),gradient=np.asarray(gradient).tolist(),gradient_requested=int(gradient_requested)))
   return value,gradient
  mode=c['mode']
  if mode==0:minimum,_=evaluate(point,False)
  elif mode==1:evaluate(point,True);minimum,_=evaluate(point,False)
  elif mode==2:
   _,gradient=evaluate(point,True);point=np.clip(point-.02*gradient/max(1,np.linalg.norm(gradient)),bounds[:,0],bounds[:,1]);minimum,_=evaluate(point,False)
  elif mode==3:minimum=10.+number
  elif mode==4:point=point+.1;minimum=-float(number)
  else:
   minimum,_=evaluate(point,False)
   if mode==5 and (c['restarts']==0 or (number-1)%(c['restarts']+1)==1):minimum=np.nan
   if mode==6:minimum=np.inf
   if mode==7:minimum=-np.inf
  runs.append(dict(initial=initial.tolist(),point=point.tolist(),minimum=float(minimum)))
  return point,minimum
 if c['family']==0:
  model=GaussianProcessRegressor(kernel=kernel,alpha=.1,normalize_y=bool(c['warm']),optimizer=optimizer,n_restarts_optimizer=c['restarts'],random_state=c['seed'])
  model.fit(x,y[:,0] if c['outputs']==1 else y);prediction,std=model.predict(query,return_std=True)
  theta=np.asarray(model.kernel_.theta)[None,:];second=np.asarray(std).reshape(4,c['outputs'])
 else:
  model=GaussianProcessClassifier(kernel=kernel,optimizer=optimizer,n_restarts_optimizer=c['restarts'],random_state=c['seed'],warm_start=bool(c['warm']),max_iter_predict=c['limit'],multi_class='one_vs_one' if c['shape'] else 'one_vs_rest')
  model.fit(x,labels);prediction=model.predict(query)
  second=model.predict_proba(query) if c['shape']==0 or c['k']==2 else np.zeros((4,c['k']))
  heads=model.base_estimator_.estimators_ if c['k']>2 else [model.base_estimator_]
  theta=np.asarray([head.kernel_.theta for head in heads])
 return dict(theta=theta.tolist(),lml=float(model.log_marginal_likelihood()),prediction=np.asarray(prediction).ravel(order='F').tolist(),second=second.tolist(),runs=runs,evaluations=evaluations)


def encode(c):
 x,y,query,labels=arrays(c);keys=['family','outputs','k','restarts','seed','warm','limit','mode','which','shape']
 return f'{len(x)} {x.shape[1]} {len(query)} '+' '.join(str(c[k]) for k in keys)+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,query,labels])


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
 import sklearn.gaussian_process._gpr,sklearn.gaussian_process._gpc
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),a.executable,root/'app/reference_gp_callable_driver.f90',*[root/'src'/(n+'.f90') for n in ['sklearn_gp_optimizer_interfaces','sklearn_gp_classification','sklearn_gaussian_process']],Path(sklearn.gaussian_process._gpr.__file__),Path(sklearn.gaussian_process._gpc.__file__)]
 frozen={str(p.resolve()):sha(p) for p in files};records=[]
 for c in configurations():
  with warnings.catch_warnings():warnings.simplefilter('ignore');expected=source(c)
  records.append(dict(config=c,source=expected,differences=[]))
 a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records),indent=2)+'\n')
 with tempfile.TemporaryDirectory(prefix='fsklearn-gp-callable-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(records))+'\n'+''.join(encode(r['config']) for r in records))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  if p.returncode:a.report.with_name(a.report.stem+'_failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
  assert p.returncode==0,(p.stdout,p.stderr);lines=iter(out.read_text().splitlines())
  def array(shape):return np.fromstring(next(lines),sep=' ').reshape(shape,order='F')
  for i,r in enumerate(records):
   ident,dim,channels,nruns,nevals,npred,nsecond=map(int,next(lines).split());assert ident==i+1
   v=dict(theta=array((channels,dim)).tolist(),lml=float(array((1,))[0]),prediction=array((npred,)).tolist(),second=array((4,nsecond)).tolist())
   starts=array((nruns,dim));ends=array((nruns,dim));minimum=array((nruns,));et=array((nevals,dim));ev=array((nevals,));eg=array((nevals,dim));flags=array((nevals,))
   v['runs']=[dict(initial=x.tolist(),point=y.tolist(),minimum=float(z)) for x,y,z in zip(starts,ends,minimum)]
   v['evaluations']=[dict(theta=x.tolist(),value=float(y),gradient=z.tolist(),gradient_requested=int(f)) for x,y,z,f in zip(et,ev,eg,flags)];r['native']=v
   for field in ['theta','lml','prediction','second']:
    actual,wanted=np.asarray(v[field]),np.asarray(r['source'][field]);exact=field=='prediction' and r['config']['family']==1
    if actual.shape!=wanted.shape or not(np.array_equal(actual,wanted) if exact else np.allclose(actual,wanted,rtol=3e-6,atol=3e-6,equal_nan=True)):r['differences'].append(field)
   for field in ['runs','evaluations']:
    if len(v[field])!=len(r['source'][field]):r['differences'].append(field+'_count');continue
    for actual,wanted in zip(v[field],r['source'][field]):
     if any(not np.allclose(actual[k],wanted[k],rtol=3e-6,atol=3e-6,equal_nan=True) for k in actual):r['differences'].append(field);break
  assert next(lines,None) is None
 assert frozen=={p:sha(p) for p in frozen};failures=[i for i,r in enumerate(records) if r['differences']]
 a.report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),rtol=3e-6,atol=3e-6),indent=2)+'\n')
 print('Callable GP optimizers:',len(records),'configurations; failures',failures[:40],flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
