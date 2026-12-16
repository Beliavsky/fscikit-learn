"""CSC and mixed MiniBatchNMF operation sequences versus installed sklearn."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.decomposition import MiniBatchNMF
from compare_nmf_sparse import storage
from compare_minibatch_sparse import fixtures as retained_fixtures,dense_boundaries,base_options
from compare_nmf_csc import clone

def base_options(seed):
 return dict(n_components=3,init=None,max_iter=5,batch_size=7,random_state=seed,max_no_improvement=None,fresh_restarts_max_iter=7,transform_max_iter=None,beta_loss=2.,tol=0.,alpha_W=0.,alpha_H='same',l1_ratio=0.,forget_factor=.7,fresh_restarts=False)

def csc_storage(data,reverse=False):
 a=data.tocsc() if issparse(data) else csc_matrix(data)
 if reverse:
  for col in range(a.shape[1]):
   lo,hi=a.indptr[col:col+2];a.indices[lo:hi]=a.indices[lo:hi][::-1];a.data[lo:hi]=a.data[lo:hi][::-1]
 a.has_sorted_indices=False;a.has_canonical_format=False
 return a

def fixtures():
 import itertools
 methods=['auto','random','nndsvd','nndsvda','nndsvdar','custom']
 configs=[]
 for method,layout,route,borrowed,wide in itertools.product(methods,range(3),range(3),range(2),range(2)):
  configs.append(dict(method=method,layout=layout,route=route,borrowed=borrowed,wide=wide,beta=2.,mixed=False))
 for method,beta,layout in itertools.product(methods,[-1.,0.,.5,1.,1.5,2.,2.5,3.,4.],range(3)):
  configs.append(dict(method=method,layout=layout,route=2,borrowed=1,wide=layout%2,beta=beta,mixed=True))
 for method,layout,borrowed in itertools.product(['auto','random'],range(3),range(2)):
  configs.append(dict(method=method,layout=layout,route=0,borrowed=borrowed,wide=True,beta=2.,mixed=True,overcomplete=True))
 for number,config in enumerate(configs):
  config.update(seed=[0,42,4294967295][number%3],cache=number%2,restarts=number%2==0)
  gen=np.random.RandomState(51);n,p=(7,13) if config['wide'] else (13,7);k=min(n,p)+1 if config.get('overcomplete') else 3
  x=gen.uniform(.2,1.5,(n,p));q=gen.uniform(.2,1.5,(4,p));w=gen.uniform(.2,.7,(n,k));h=gen.uniform(.2,.7,(k,p))
  c=base_options(7);c.update(n_components=k,init=None if config['method']=='auto' else config['method'],
   max_iter=3,batch_size=4,fresh_restarts_max_iter=4,transform_max_iter=5,beta_loss=config['beta'],
   alpha_W=.01,alpha_H=.02,l1_ratio=.3,fresh_restarts=config['restarts'])
  route=config['route'];ops=[3 if route==0 else 1 if route==1 else 2,4 if route<2 else 2,2 if route<2 else 4,4 if route<2 else 3,3 if route==0 else 1 if route==1 else 2,4]
  sequence=[]
  for step,op in enumerate(ops):
   data=q.copy() if op==4 else x.copy();layout=(config['layout']+step)%3 if config['mixed'] else config['layout']
   if layout==1:data=csr_matrix(data)
   elif layout==2:data=csc_storage(data,reverse=step%2==1)
   sequence.append((op,data,c.copy(),(w.copy(),h.copy()) if op!=4 and config['method']=='custom' else None))
  yield config,sequence

def fl(a):return ' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel())

def serialize(ops,config):
 from compare_minibatch_csc import serialize as original
 text=original(ops);first,rest=text.split('\n',1)
 return f"{first} {config['seed']} {config['borrowed']} {config['cache']}\n"+rest

def source(ops,config):
 rng=np.random.RandomState(config['seed'])
 if config['cache']:rng.normal()
 model=MiniBatchNMF();expected={};step=0;error=None
 try:
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   for step,(op,data,c,custom) in enumerate(ops,1):
    c=dict(c,random_state=rng if config['borrowed'] else 7)
    model.set_params(**c);data=clone(data);kw={} if custom is None else dict(W=custom[0].copy(),H=custom[1].copy());prefix=f'{step}_';result=None
    if op==1:model.fit(data,**kw)
    elif op==2:model.partial_fit(data,**kw)
    elif op==3:result=model.fit_transform(data,**kw)
    elif op==4:result=model.transform(data)
    else:result=model.inverse_transform(data)
    if result is not None:expected[prefix+'result']=np.asarray(result).ravel(order='F').tolist()
    if issparse(data):expected[prefix+'input_preserved']=[1.]
    expected[prefix+'components']=model.components_.ravel(order='F').tolist();expected[prefix+'numerator']=model._components_numerator.ravel(order='F').tolist();expected[prefix+'denominator']=model._components_denominator.ravel(order='F').tolist()
    expected[prefix+'meta']=[model.n_features_in_,model.n_components_,model._batch_size,model._transform_max_iter,model.n_steps_,getattr(model,'n_iter_',0)]
    expected[prefix+'resolved']=[model._beta_loss,model._gamma,model._rho]
    expected[prefix+'convergence']=[np.nan if getattr(model,'_ewa_cost',None) is None else model._ewa_cost,np.nan if getattr(model,'_ewa_cost_min',None) is None else model._ewa_cost_min,getattr(model,'_no_improvement',0)]
    expected[prefix+'error']=[getattr(model,'reconstruction_err_',np.nan)]
    for t in range(1,4):expected[prefix+'tail'+str(t)]=[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))]
 except Exception as exc:error=f'{type(exc).__name__}: {exc}'
 return expected,error,step

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
 a=ap.parse_args();binary=hashlib.sha256(a.executable.read_bytes()).hexdigest();records=[];errors={};certificates=[];groups=accepted=rejected=0
 for index,(config,ops) in enumerate(fixtures()):
  text=serialize(ops,config);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  process=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
  expected,error,step=source(ops,config);actual={};differences=[]
  if process.returncode==0 and error is None:
   for line in out.read_text().splitlines():
    key,*values=line.split();actual[key]=np.array(values,dtype=float).tolist()
   if actual.keys()!=expected.keys():differences.append('fields')
   for key in actual.keys()&expected.keys():
    tol=0 if key.endswith(('meta','input_preserved')) or '_tail' in key else 3e-8
    got=np.asarray(actual[key]);want=np.asarray(expected[key])
    if got.shape!=want.shape:
     differences.append(key);groups+=1;continue
    finite=np.isfinite(got)&np.isfinite(want)
    if not ((np.allclose(got[:1],want[:1],atol=1e-14,rtol=1e-14) and np.array_equal(got[1:],want[1:])) if '_tail' in key else np.allclose(got,want,atol=tol,rtol=tol,equal_nan=True)):
     certified=False
     step_number=int(key.split('_',1)[0])
     fits=[i for i,o in enumerate(ops[:step_number]) if o[0] in [1,3]]
     if key.endswith('_error') and fits:
      fit=fits[-1];fitop,x,c,_=ops[fit];prefix=f'{fit+1}_'
      if c['beta_loss']==2 and fitop==3 and np.all(np.isfinite(got)) and np.all(np.isfinite(want)):
       x=x.toarray() if issparse(x) else x
       w=np.asarray(expected[prefix+'result']).reshape((x.shape[0],-1),order='F')
       h=np.asarray(expected[prefix+'components']).reshape((w.shape[1],x.shape[1]),order='F')
       residual=float(np.linalg.norm(x-w@h));bound=64*np.finfo(float).eps*max(1.,float(np.sum(x*x)))
       certified=residual<1e-12 and bool(np.all(got**2<bound) and np.all(want**2<bound))
       if certified:certificates.append(dict(case=index,field=key,direct_residual=residual,squared_error_bound=bound,native=got.tolist(),source=want.tolist()))
     if not certified:differences.append(key)
    field=key.split('_',1)[1];errors[field]=max(errors.get(field,0),float(np.max(abs(got[finite]-want[finite]),initial=0)))
    groups+=1
   accepted+=1
  elif (process.returncode==0)!=(error is None):differences.append('acceptance')
  if error is not None:rejected+=1
  stages=[int(s.split()[-1]) for s in process.stdout.splitlines() if s.startswith('minibatch_stage ')];native_step=stages[-1] if stages else None
  if error is not None and process.returncode==1 and native_step!=step:differences.append('error_step')
  if process.returncode not in [0,1] or process.returncode==1 and 'fscikit-learn:' not in process.stdout:differences.append('abnormal_native_exit')
  if 'SIGFPE' in process.stderr or 'Fortran runtime error' in process.stderr:differences.append('unsafe_native_exit')
  records.append(dict(index=index,config=config,source_error=error,source_step=step,native_step=native_step,
     returncode=process.returncode,differences=sorted(differences)))
  if not differences:
   for suffix in ['.in','.out','.expected.json','.stderr']:
    old=a.report.with_name(a.report.stem+'_case_'+str(index)).with_suffix(suffix)
    if old.exists():
     assert old.resolve().parent==a.report.resolve().parent and not old.is_symlink()
     old.unlink()
  if differences:
   destination=a.report.with_name(a.report.stem+'_case_'+str(index));destination.with_suffix('.in').write_text(text)
   destination.with_suffix('.out').write_text(out.read_text() if out.exists() else '')
   destination.with_suffix('.expected.json').write_text(json.dumps(expected,indent=2))
   destination.with_suffix('.stderr').write_text(process.stderr)
  if index%80==0:print(index+1,'CSC MiniBatchNMF configurations checked',flush=True)
 assert binary==hashlib.sha256(a.executable.read_bytes()).hexdigest()
 path=Path(sklearn.__file__).parent/'decomposition/_nmf.py'
 report=dict(status='passed' if not any(r['differences'] for r in records) else 'failed',configurations=len(records),accepted=accepted,
    matching_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),groups=groups,
    sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,max_absolute_errors=errors,
    source_sha256={'decomposition/_nmf.py':hashlib.sha256(path.read_bytes()).hexdigest()},native_sha256=binary,
    validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),roundoff_certificates=certificates,failures=[r['index'] for r in records if r['differences']],records=records)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',accepted,'accepted;',rejected,'source rejections;',len(report['failures']),'differences',flush=True)
 assert not report['failures'],report['failures'][:12]
if __name__=='__main__':main()
