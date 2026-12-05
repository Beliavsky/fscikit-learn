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
 for storage,kind,weighted,fitted,style in itertools.product(range(2),range(9),range(2),range(2),range(3)):
  if weighted and kind in [6,7]:continue
  yield dict(storage=storage,kind=kind,weighted=weighted,fitted=fitted,style=style,scenario='normal')
 for storage,kind,scenario in itertools.product(range(2),[0,1,2,3,4,8],['nan','target','empty','weights','continuous']):
  yield dict(storage=storage,kind=kind,weighted=1,fitted=0,style=0,scenario=scenario)

def inputs(c):
 x=shared.sparse(18,6,c['style'],17);x.data=np.abs(x.data)
 x=x if c['storage']==0 else x.tocsc();dense=x.toarray();rng=np.random.RandomState(71)
 y=(np.arange(18)%3*7-4).astype(float) if c['kind'] in [3,4,5,7,8] else 2+dense[:,0]*.7+dense[:,1]*.2+rng.normal(size=18)*.03
 w=np.ones(18);w[:2]=0
 if c['scenario']=='nan':x.data[0]=np.nan
 if c['scenario']=='target':y=y[:-1]
 if c['scenario']=='empty':x=x[:0,:];y=y[:0];w=w[:0]
 if c['scenario']=='weights':w=w[:-1]
 if c['scenario']=='continuous':y=y+.125
 return x,y,w

def model(c):
 kinds=[LinearRegression(),Ridge(alpha=.5,solver='lsqr',tol=1e-10),
  SGDRegressor(max_iter=5,tol=None,random_state=17,shuffle=False,learning_rate='constant',eta0=.01,warm_start=True),
  LogisticRegression(solver='lbfgs',max_iter=200,tol=1e-10,warm_start=True),
  SGDClassifier(loss='log_loss',max_iter=5,tol=None,random_state=17,shuffle=False,learning_rate='constant',eta0=.01,warm_start=True),
  Perceptron(max_iter=5,tol=None,shuffle=False,random_state=17,warm_start=True),
  PassiveAggressiveRegressor(max_iter=5,tol=None,shuffle=False,random_state=17,warm_start=True),
  PassiveAggressiveClassifier(max_iter=5,tol=None,shuffle=False,random_state=17,warm_start=True),MultinomialNB()]
 return kinds[c['kind']]

def emit_sparse(result,prefix,x):
 result.update({prefix+'_shape':np.array(x.shape),prefix+'_ptr':x.indptr+1,prefix+'_idx':x.indices+1,prefix+'_data':x.data.copy()})

def oracle(c,x,y,w):
 base=model(c);kw=dict(sample_weight=w) if c['weighted'] else {}
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['fitted']:base.fit(x,y,**kw)
  getter=(lambda m:m.feature_log_prob_) if c['kind']==8 else 'auto'
  selector=SelectFromModel(base,importance_getter=getter)
  z=selector.fit_transform(x,y,**kw);base=selector.estimator_;mask=selector.get_support()
  coefficients=base.feature_log_prob_ if c['kind']==8 else base.coef_
  scores=np.sum(abs(coefficients),axis=0) if coefficients.ndim==2 else abs(coefficients)
  bias=base.class_log_prior_ if c['kind']==8 else np.atleast_1d(base.intercept_)
  result=dict(coefficients=coefficients.ravel(),bias=bias,mask=mask.astype(int),indices=selector.get_support(indices=True)+1,threshold=[selector.threshold_],scores=scores,names=np.arange(1,x.shape[1]+1)[mask],preserved=[1])
  emit_sparse(result,'selected',z if sp.issparse(z) else sp.csr_matrix(z))
  if mask.any():emit_sparse(result,'inverse',selector.inverse_transform(z if sp.issparse(z) else sp.csr_matrix(z)))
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
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-model-fit-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,y,w=inputs(c);original=(x.indptr.copy(),x.indices.copy(),x.data.copy());state=np.random.get_state();error=None
   try:expected=oracle(c,x,y,w)
   except (ValueError,TypeError,AttributeError,IndexError) as e:error=str(e)
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,z,equal_nan=True) for v,z in zip(original,(x.indptr,x.indices,x.data)))
   # Separate target/weight counts are serialized, so malformed weights reject natively.
   lines=[f"{c['storage']} {c['kind']} {c['weighted']} {c['fitted']}",str(len(y)),' '.join(format(v,'.17g') for v in y),str(len(w)),' '.join(format(v,'.17g') for v in w),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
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
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n');print('Sparse model fit:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
