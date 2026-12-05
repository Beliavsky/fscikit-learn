"""CSC Huber controls, warm states, unused storage and query validation."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.linear_model import HuberRegressor
import sklearn.linear_model._huber as source
import compare_huber_controls as prior

def fixtures():
 for seed,style,rank,weights,intercept,cap in itertools.product([0,42],range(2),range(2),range(3),range(2),[0,1,5,200]):
  yield dict(seed=seed,style=style,rank=rank,weights=weights,intercept=intercept,cap=cap,kind='cold',steps=1,scenario='normal')
 for seed,style,rank,weights,intercept in itertools.product([0,42],range(2),range(2),range(3),range(2)):
  yield dict(seed=seed,style=style,rank=rank,weights=weights,intercept=intercept,cap=200,kind='warm',steps=3,scenario='normal')
 for style,scenario in itertools.product(range(2),['inactive','inactive_nan_fit','query_nan_tail','active_nan','weight_nan','bad_targets','query_width']):
  yield dict(seed=7,style=style,rank=1,weights=1,intercept=1,cap=200,kind='cold',steps=1,scenario=scenario)

def matrix(values,style):
 if style==0:return sp.csc_matrix(values)
 rows=prior.matrix(values.T,2)
 return sp.csc_matrix((rows.data.copy(),rows.indices.copy(),rows.indptr.copy()),shape=values.shape)

def arrays(c,step):
 legacy=dict(seed=c['seed'],weights=2 if c['weights']==1 else 3 if c['weights']==2 else 0)
 x,y,w,q=prior.arrays(legacy,step);x=matrix(x,c['style']);q=matrix(q,c['style']);y=y[:,None]
 if c['scenario']=='bad_targets':y=np.column_stack([y,y])
 if c['scenario']=='weight_nan':w[0]=np.nan
 if c['scenario']=='active_nan':x.data[0]=np.nan
 if c['scenario'] in ['inactive','inactive_nan_fit']:
  x.data=np.append(x.data,np.nan if c['scenario']=='inactive_nan_fit' else 9.);x.indices=np.append(x.indices,0).astype(np.int32)
 if c['scenario']=='query_nan_tail':q.data=np.append(q.data,np.nan);q.indices=np.append(q.indices,0).astype(np.int32)
 if c['scenario']=='query_width':q=q[:,:-1]
 qy=q.toarray()@np.linspace(-1.,2.,q.shape[1])+.7;qw=1+np.arange(q.shape[0])%3
 intercept=c['intercept'] if step!=1 else 1-c['intercept']
 return x,y,w,q,qy,qw,intercept

def wire(c):
 lines=[str(c['steps'])]
 def emit(a):lines.append(' '.join(format(v,'.17g') for v in np.asarray(a).ravel(order='F')))
 def sparse(a):
  lines.append(f'{a.shape[0]} {a.shape[1]} {len(a.data)} {len(a.indptr)}');emit(a.indptr+1);emit(a.indices+1);emit(a.data)
 for step in range(c['steps']):
  x,y,w,q,qy,qw,intercept=arrays(c,step)
  lines.append(' '.join(map(str,[c['rank'],c['weights'],intercept,int(c['kind']=='warm'),1.8,.2,1e-8,c['cap'],len(y),y.shape[1]])))
  emit(y);emit(w);sparse(x);sparse(q);emit(qy);emit(qw)
 return '\n'.join(lines)+'\n'

def oracle(c):
 model=HuberRegressor();expected={};original=source.optimize.minimize;optimizer=[]
 def observe(*args,**kwargs):
  result=original(*args,**kwargs);optimizer.append(result);return result
 try:
  source.optimize.minimize=observe
  for step in range(c['steps']):
   x,y,w,q,qy,qw,intercept=arrays(c,step);saved=(x.data.copy(),x.indices.copy(),x.indptr.copy(),q.data.copy(),q.indices.copy(),q.indptr.copy(),y.copy(),w.copy())
   model.set_params(epsilon=1.8,alpha=.2,tol=1e-8,max_iter=c['cap'],fit_intercept=bool(intercept),warm_start=c['kind']=='warm')
   with warnings.catch_warnings(),np.errstate(all='ignore'):
    warnings.simplefilter('ignore');model.fit(x,y[:,0] if c['rank']==0 else y,sample_weight=None if c['weights']==0 else w if c['weights']==1 else w[0])
    result=dict(coef=model.coef_.copy(),parameters=[model.intercept_,model.scale_,optimizer[-1].fun],prediction=model.predict(q),outliers=model.outliers_.astype(int),metadata=[model.n_features_in_,model.n_iter_,int(optimizer[-1].status==0)],scores=[model.score(q,qy),model.score(q,qy,sample_weight=qw)],target=y.ravel(order='F'),weights=w,preserved=[1])
   for name,a in [('input',x),('query',q)]:result.update({name+'_shape':a.shape,name+'_ptr':a.indptr+1,name+'_idx':a.indices+1,name+'_data':a.data.copy()})
   assert all(np.array_equal(a,b,equal_nan=True) for a,b in zip(saved,(x.data,x.indices,x.indptr,q.data,q.indices,q.indptr,y,w)))
   expected.update({str(step+1)+'_'+k:v for k,v in result.items()})
 finally:source.optimize.minimize=original
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import scipy.optimize._lbfgsb_py as lbfgsb_py
 import scipy.optimize._lbfgsb as lbfgsb
 import numpy._core._multiarray_umath as numpy_kernel
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(Path(p).resolve()):sha(p) for p in [__file__,a.executable,prior.__file__,*[m.__file__ for m in [source,sp._csr,sp._csc,sp._sparsetools,lbfgsb_py,lbfgsb,numpy_kernel]]]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-huber-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   state=np.random.get_state();error=None
   try:expected=oracle(c)
   except (ValueError,IndexError) as e:error=type(e).__name__+': '+str(e)
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   inp.write_text(wire(c));p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];numeric={}
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or any(s in p.stderr for s in ['SIGFPE','SIGSEGV','Fortran runtime error'])):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys()
    for key,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[key]
     if key.split('_',1)[1] in ['coef','parameters','prediction','scores']:
      if not np.array_equal(value,wanted,equal_nan=True):
       finite=np.isfinite(value)&np.isfinite(wanted);numeric[key]=float(np.max(abs(value[finite]-wanted[finite])/(1+abs(wanted[finite])))) if finite.any() else 0.
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-8,equal_nan=True):differences.append(key)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(key)
   records.append(dict(case=number,config=c,source_error=error,differences=differences,numeric_differences=numeric,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,solver_tolerance=dict(rtol=3e-8,atol=3e-8),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('CSC Huber:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
