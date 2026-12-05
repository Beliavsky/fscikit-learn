"""Compare sparse SelectFromModel partial-fit checkpoints against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import SGDRegressor,SGDClassifier,Perceptron,PassiveAggressiveRegressor,PassiveAggressiveClassifier
from sklearn.neural_network import MLPRegressor,MLPClassifier
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB
from sklearn.feature_selection import SelectFromModel
import compare_csr_projections as shared
CLASSIFIERS={1,3,4,5,6,7,9};UNWEIGHTED={2,3,8,9}

def fixtures():
 for storage,kind,weighted,mode in itertools.product(range(3),range(10),range(2),range(3)):
  yield dict(storage=storage,kind=kind,weighted=weighted,mode=mode,scenario='normal')
 for storage,kind,scenario in itertools.product(range(3),[0,1,5,9],['target','width','nan','classes','weights','empty']):
  yield dict(storage=storage,kind=kind,weighted=int(kind!=9 or scenario=='weights'),mode=0,scenario=scenario)

def model(kind):
 common=dict(shuffle=False,random_state=17)
 return [SGDRegressor(learning_rate='constant',eta0=.01,**common),SGDClassifier(loss='log_loss',learning_rate='constant',eta0=.01,**common),
  PassiveAggressiveRegressor(**common),PassiveAggressiveClassifier(**common),Perceptron(**common),
  MultinomialNB(),BernoulliNB(),ComplementNB(),MLPRegressor(hidden_layer_sizes=(3,),**common),MLPClassifier(hidden_layer_sizes=(3,),**common)][kind]

def inputs(c):
 result=[]
 for b in range(3):
  x=shared.sparse(6,5,2 if c['mode']==1 else 0,17+b);x.data=abs(x.data)
  storage=c['storage'] if c['storage']<2 else b%2
  if storage==1:x=x.tocsc()
  y=(np.arange(6)%3*7-3).astype(float) if c['kind'] in CLASSIFIERS else 2+x.toarray()[:,0]*.7+x.toarray()[:,1]*.2
  w=np.ones(6);w[0]=0
  include=c['kind'] in CLASSIFIERS and b==0
  classes=np.array([-3,4,11]) if include else np.array([],dtype=int)
  if c['scenario']=='classes' and b==0:
   include=c['kind'] not in CLASSIFIERS;classes=np.array([-3,4,11]) if include else np.array([],dtype=int)
  if b==1:
   if c['scenario']=='target':y=y[:-1]
   if c['scenario']=='width':x=x[:,:-1]
   if c['scenario']=='nan':x.data[0]=np.nan
   if c['scenario']=='weights':w=w[:-1]
   if c['scenario']=='empty':x=x[:0,:];y=y[:0];w=w[:0]
  result.append((storage,x,y,w,include,classes))
 return result

def emit_sparse(result,prefix,x):
 result.update({prefix+'_shape':np.array(x.shape),prefix+'_ptr':x.indptr+1,prefix+'_idx':x.indices+1,prefix+'_data':x.data.copy()})


def coefficient_arrays(m,kind):
 if kind in [8,9]:return m.coefs_[0].T,m.intercepts_[0]
 if kind in [5,6,7]:return m.feature_log_prob_,m.class_log_prior_
 return m.coef_,np.atleast_1d(m.intercept_)

def oracle(c,batches):
 base=model(c['kind']);cap_calls=0
 def cap(x):
  nonlocal cap_calls
  cap_calls+=1;return x.shape[1]//2
 def getter(m):return coefficient_arrays(m,c['kind'])[0]
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['mode']>0:
   storage,x,y,w,include,classes=batches[0];kw={}
   if include:kw['classes']=classes
   if c['weighted'] and not(c['mode']==2 and c['kind'] in UNWEIGHTED):kw['sample_weight']=w
   base.partial_fit(x,y,**kw)
  selector=SelectFromModel(base,prefit=c['mode']==2,importance_getter=getter,max_features=cap if c['mode'] else None)
  result={}
  for b,(storage,x,y,w,include,classes) in enumerate(batches,1):
   kw={}
   if include:kw['classes']=classes
   if c['weighted']:kw['sample_weight']=w
   selector.partial_fit(x,y,**kw);coefs,bias=coefficient_arrays(selector.estimator_,c['kind'])
   scores=abs(coefs) if coefs.ndim==1 else np.linalg.norm(coefs,ord=1,axis=0)
   mask=selector.get_support();prefix=f'b{b}_';result.update({prefix+'coefficients':coefs.ravel().copy(),prefix+'bias':bias.copy(),prefix+'scores':scores,prefix+'threshold':[selector.threshold_],prefix+'mask':mask.astype(int),prefix+'indices':selector.get_support(indices=True)+1,prefix+'metadata':[selector.n_features_in_,getattr(selector,'max_features_',-1),cap_calls]})
   z=selector.transform(x);emit_sparse(result,prefix+'selected',z if sp.issparse(z) else sp.csr_matrix(z));emit_sparse(result,prefix+'input',x)
 result['preserved']=[1];return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._from_model as source
 import sklearn.feature_selection._base as selector
 import sklearn.linear_model._stochastic_gradient as sgd
 import sklearn.neural_network._multilayer_perceptron as mlp
 import sklearn.naive_bayes as nb
 import sklearn.utils.validation as validation
 modules=[source,selector,sgd,mlp,nb,validation,sp._csr,sp._csc,sp._compressed,sp._sparsetools,shared]
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [Path(__file__),a.executable,*[m.__file__ for m in modules]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-model-partial-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   batches=inputs(c);saved=[(x.indptr.copy(),x.indices.copy(),x.data.copy()) for _,x,*_ in batches];state=np.random.get_state();error=None
   try:expected=oracle(c,batches)
   except (ValueError,TypeError,AttributeError,IndexError) as e:error=str(e)
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,z,equal_nan=True) for old,(_,x,*_) in zip(saved,batches) for v,z in zip(old,(x.indptr,x.indices,x.data)))
   cap_mode=0 if not c['mode'] else 1 if batches[0][0]==0 else 2
   lines=[f"{c['kind']} {c['mode']} {c['weighted']} {cap_mode} {len(batches)}"]
   for storage,x,y,w,include,classes in batches:
    lines.extend([f'{storage} {int(include)}',str(len(y)),' '.join(format(v,'.17g') for v in y),str(len(w)),' '.join(format(v,'.17g') for v in w),str(len(classes)),' '.join(map(str,classes)),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)])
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
     if field.endswith(('_coefficients','_bias','_scores','_threshold')):
      if not np.array_equal(value,wanted,equal_nan=True):numeric[field]=float(np.max(abs(value-wanted)/(1+abs(wanted))))
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-8,equal_nan=True):differences.append(field)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,numeric_differences=numeric,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 data=dict(configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,inherited_solver_tolerance=dict(rtol=3e-8,atol=3e-8),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n');print('Sparse model partial:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
