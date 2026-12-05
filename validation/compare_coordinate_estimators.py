"""Source estimator checks for weighted/warm independent coordinate fits."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import ElasticNet,Lasso
import compare_csr_projections as shared

def config(**kw):
 c=dict(kind=0,storage=0,rank=0,positive=0,intercept=1,selection=0,weightmode=0,warm=0,maxiter=300,seed=17,alpha=.05,ratio=.6,tol=1e-9,scalar=2.,scenario='normal');c.update(kw);return c

def fixtures():
 for kind,storage,rank,positive,intercept,selection,warm in itertools.product(range(2),range(3),range(3),range(2),range(2),range(2),range(2)):
  yield config(kind=kind,storage=storage,rank=rank,positive=positive,intercept=intercept,selection=selection,warm=warm,weightmode=(rank+positive+intercept)%3)
 for kind,storage in itertools.product(range(2),range(3)):
  yield config(kind=kind,storage=storage,alpha=1e-15,maxiter=100,scenario='constant')
 for kind,storage,scalar in itertools.product(range(2),range(3),[-1.,0.,np.inf,np.nan]):
  yield config(kind=kind,storage=storage,weightmode=2,scalar=scalar)
 for kind,storage,scenario in itertools.product(range(2),range(3),['alpha','tolerance','iterations','seed','target','nan','ynan','weights','zero_weights']):
  yield config(kind=kind,storage=storage,weightmode=1,scenario=scenario)

def inputs(c):
 x=shared.sparse(18,6,2 if c['rank']==2 else 0,17);x=x if c['storage']==1 else x.tocsc();dense=x.toarray();rng=np.random.RandomState(71)
 target=np.column_stack([2+.7*dense[:,j]-.3*dense[:,(j+1)%6]+rng.normal(size=18)*.02 for j in range(2 if c['rank']==2 else 1)])
 weights=1+np.arange(18)%3;weights=weights.astype(float);weights[:2]=0
 if c['scenario']=='constant':target[:]=3
 if c['scenario']=='target':target=target[:-1]
 if c['scenario']=='nan':x.data[0]=np.nan
 if c['scenario']=='ynan':target[0,0]=np.nan
 if c['scenario']=='weights':weights=weights[:-1]
 if c['scenario']=='zero_weights':weights[:]=0
 return x,target,weights

def controls(c):
 r=c.copy()
 for scenario,key,value in [('alpha','alpha',-1.),('tolerance','tol',-1.),('iterations','maxiter',0),('seed','seed',-1)]:
  if c['scenario']==scenario:r[key]=value
 return r

def oracle(c,x,target,weights):
 r=controls(c);options=dict(alpha=r['alpha'],tol=r['tol'],max_iter=r['maxiter'],fit_intercept=bool(c['intercept']),positive=bool(c['positive']),selection='random' if c['selection'] else 'cyclic',random_state=r['seed'],warm_start=bool(c['warm']))
 model=Lasso(**options) if c['kind'] else ElasticNet(l1_ratio=c['ratio'],**options)
 design=np.asfortranarray(x.toarray()) if c['storage']==0 else x
 y=target[:,0] if c['rank']==0 else np.asfortranarray(target)
 kw={} if c['weightmode']==0 else dict(sample_weight=weights if c['weightmode']==1 else c['scalar'])
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['warm']:
   model.set_params(alpha=c['alpha']*2,max_iter=2);model.fit(design,y,**kw);model.set_params(alpha=r['alpha'],max_iter=r['maxiter'])
  model.fit(design,y,**kw)
  prediction=np.asarray(model.predict(design)).reshape(x.shape[0],-1)
 result=dict(coefficients=model.coef_.ravel(),intercept=np.atleast_1d(model.intercept_),dual_gaps=np.atleast_1d(model.dual_gap_),iterations=np.atleast_1d(model.n_iter_),prediction=prediction.ravel(),metadata=[x.shape[1],target.shape[1],int(c['rank']!=0)],target=target.ravel(order='F'),weights=weights,preserved=[1])
 result.update(input_shape=x.shape,input_ptr=x.indptr+1,input_idx=x.indices+1,input_data=x.data.copy());return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.linear_model._coordinate_descent as source
 import sklearn.linear_model._base as base
 import sklearn.linear_model._cd_fast as kernel
 import sklearn.utils.sparsefuncs as sparsefuncs
 import numpy._core._multiarray_umath as numpy_kernel
 modules=[source,base,kernel,sparsefuncs,numpy_kernel,sp._csr,sp._csc,sp._sparsetools,shared]
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [Path(__file__),a.executable,*[m.__file__ for m in modules]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-coordinate-estimators-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,y,w=inputs(c);state=np.random.get_state();saved=(x.indptr.copy(),x.indices.copy(),x.data.copy());error=None
   try:expected=oracle(c,x,y,w)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as e:error=str(e)
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,z,equal_nan=True) for v,z in zip(saved,(x.indptr,x.indices,x.data)))
   r=controls(c);lines=[' '.join(str(r[k]) for k in ['kind','storage','rank','positive','intercept','selection','weightmode','warm','maxiter','seed','alpha','ratio','tol','scalar']),f'{y.shape[0]} {y.shape[1]}',' '.join(format(v,'.17g') for v in y.ravel(order='F')),str(len(w)),' '.join(format(v,'.17g') for v in w),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];numeric={}
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    lines=iter(out.read_text().splitlines());actual={}
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys()
    for field,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[field]
     if field in ['coefficients','intercept','dual_gaps','prediction']:
      if not np.array_equal(value,wanted,equal_nan=True):numeric[field]=float(np.max(abs(value-wanted)/(1+abs(wanted))))
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-9,equal_nan=True):differences.append(field)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
   records.append(dict(case=number,config=c,source_error=error,differences=differences,numeric_differences=numeric,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 data=dict(configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,solver_tolerance=dict(rtol=3e-8,atol=3e-9),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n');print('Coordinate estimators:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
