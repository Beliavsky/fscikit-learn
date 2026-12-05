"""Source comparisons for sparse SelectFromModel fitting; inherited solver tolerances."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LinearRegression,Ridge,SGDRegressor,LogisticRegression,SGDClassifier,Perceptron,PassiveAggressiveRegressor,PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_selection import SelectFromModel
import compare_csr_projections as shared

def fixtures():
 for storage,kind,targets,order,mode,weighted in itertools.product(range(3),range(2),[1,2,3],[1.,2.,-1.,np.inf,-np.inf],range(3),range(2)):
  yield dict(storage=storage,kind=kind,targets=targets,order=order,mode=mode,weighted=weighted,int_targets=int(targets==3),scenario='normal')
 for storage,kind,scenario in itertools.product(range(3),range(2),['nan','target','empty','weights','zero_outputs']):
  yield dict(storage=storage,kind=kind,targets=2,order=1.,mode=0,weighted=1,int_targets=0,scenario=scenario)

def inputs(c):
 x=shared.sparse(18,6,c['mode'],17);x=x if c['storage']==1 else x.tocsc();dense=x.toarray();rng=np.random.RandomState(71)
 y=np.column_stack([2+dense[:,j]*.7+dense[:,(j+1)%6]*.2+rng.normal(size=18)*.03 for j in range(c['targets'])])
 if c['int_targets']:y=np.trunc(y*7).astype(int)
 w=np.ones(18);w[:2]=0
 if c['scenario']=='nan':y[0,0]=np.nan
 if c['scenario']=='target':y=y[:-1]
 if c['scenario']=='empty':x=x[:0,:];y=y[:0];w=w[:0]
 if c['scenario']=='weights':w=w[:-1]
 if c['scenario']=='zero_outputs':y=y[:,:0]
 return x,y,w

def model(c):
 if c['kind']==0:return LinearRegression()
 alpha=np.full(c['targets'],.5)
 if len(alpha)>1:alpha[-1]=2
 return Ridge(alpha=alpha,solver='lsqr',tol=1e-10)

def emit_sparse(result,prefix,x):
 result.update({prefix+'_shape':np.array(x.shape),prefix+'_ptr':x.indptr+1,prefix+'_idx':x.indices+1,prefix+'_data':x.data.copy()})

def emit_dense(result,prefix,x):
 result.update({prefix+'_shape':x.shape,prefix+'_ptr':[],prefix+'_idx':[],prefix+'_data':x.ravel()})

def oracle(c,x,y,w):
 base=model(c);kw=dict(sample_weight=w) if c['weighted'] else {};design=np.ascontiguousarray(x.toarray()) if c['storage']==0 else x
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['mode']>0:base.fit(design,y,**kw)
  selector=SelectFromModel(base,prefit=c['mode']==2,norm_order=int(c['order']) if np.isfinite(c['order']) else c['order'])
  z=selector.fit_transform(design,y,**kw);base=selector.estimator_;mask=selector.get_support()
  coefficients=base.coef_;scores=abs(coefficients) if coefficients.ndim==1 else np.linalg.norm(coefficients,axis=0,ord=c['order'])
  result=dict(coefficients=coefficients.ravel(),bias=np.atleast_1d(base.intercept_),mask=mask.astype(int),indices=selector.get_support(indices=True)+1,threshold=[selector.threshold_],scores=scores,names=np.arange(1,x.shape[1]+1)[mask],preserved=[1])
  if c['storage']==0:emit_dense(result,'selected',z)
  else:emit_sparse(result,'selected',z if sp.issparse(z) else sp.csr_matrix(z))
  if mask.any():
   back=selector.inverse_transform(z)
   if c['storage']==0:emit_dense(result,'inverse',back)
   else:emit_sparse(result,'inverse',back)
  else:
   for field in ['shape','ptr','idx','data']:result['inverse_'+field]=[]
 emit_sparse(result,'input',x)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._from_model as source
 import sklearn.feature_selection._base as selector
 import sklearn.linear_model._base as ols
 import sklearn.linear_model._ridge as ridge
 import sklearn.linear_model._stochastic_gradient as sgd
 import sklearn.linear_model._logistic as logistic
 import sklearn.naive_bayes as nb
 import sklearn.utils.validation as validation
 modules=[source,selector,ols,ridge,sgd,logistic,nb,validation,sp._csr,sp._csc,sp._compressed,sp._sparsetools,shared]
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [Path(__file__),a.executable,*[m.__file__ for m in modules]]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-model-matrix-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,y,w=inputs(c);original=(x.indptr.copy(),x.indices.copy(),x.data.copy());state=np.random.get_state();error=None
   try:expected=oracle(c,x,y,w)
   except (ValueError,TypeError,AttributeError,IndexError) as e:error=str(e)
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,z,equal_nan=True) for v,z in zip(original,(x.indptr,x.indices,x.data)))
   lines=[f"{c['storage']} {c['kind']} {c['weighted']} {c['mode']} {c['int_targets']} {c['order']}",f'{y.shape[0]} {y.shape[1]}',' '.join(format(v,'.17g') for v in y.ravel(order='F')),str(len(w)),' '.join(format(v,'.17g') for v in w),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];numeric={}
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    lines=iter(out.read_text().splitlines());actual={}
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys(),(actual.keys(),expected.keys())
    for field,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[field]
     if field in ['coefficients','bias','scores','threshold']:
      if not np.array_equal(value,wanted,equal_nan=True):numeric[field]=float(np.max(abs(value-wanted)/(1+abs(wanted))))
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-8,equal_nan=True):differences.append(field)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,numeric_differences=numeric,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 data=dict(configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,inherited_solver_tolerance=dict(rtol=3e-8,atol=3e-8),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n');print('Sparse model matrix:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
