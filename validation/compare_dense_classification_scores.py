"""Dense paired classification scores and six selectors, sklearn 1.6.1.

C-contiguous Source inputs. All statistics, masks and storage are strict;
distribution probabilities retain the explicitly recorded approximation contract.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import SelectPercentile,SelectFpr,SelectFdr,SelectFwe,GenericUnivariateSelect,SelectKBest,f_classif,chi2

def config(**kw):return dict(kind=5,score=0,action=0,control=2,seed=0,n=17,p=4,classes=3,scenario='random')|kw

def fixtures():
 for kind,score,classes,seed in itertools.product(range(6),range(2),[1,2,3,5],[0,42]):
  yield config(kind=kind,score=score,classes=classes,seed=seed,action=int(seed==42),control=50 if kind==0 else 2 if kind>=4 else .05)
 for n,p,classes,score in itertools.product([1,2,8,129,257,513],[1,3],[1,2,3,9],range(2)):
  yield config(n=n,p=p,classes=min(n,classes),score=score,action=2)
 for n,p in itertools.product([8,17,129],range(1,18)):
  yield config(n=n,p=p,classes=2,score=1,scenario='large_offset',action=2)
 for scenario,classes,score in itertools.product(['zero','constant','separate','large_offset','huge','tiny','tiny_signal','negative','nan','inf','labels','empty','query_nan','width'],[1,2,3],range(2)):
  yield config(scenario=scenario,classes=classes,score=score)

def inputs(c):
 rng=np.random.RandomState(c['seed']+71);x=rng.normal(size=(c['n'],c['p']));q=rng.normal(size=(5,c['p']))
 if c['score']:x=np.abs(x);q=np.abs(q)
 y=np.arange(c['n'])%c['classes']*13-7
 if c['scenario']=='zero':x[:]=0
 if c['scenario']=='constant':x[:]=2
 if c['scenario']=='separate':x[:]=y[:,None]+8
 if c['scenario']=='large_offset':x+=1e12
 if c['scenario']=='huge':x*=1e200
 if c['scenario']=='tiny':x*=1e-160
 if c['scenario']=='tiny_signal':x[:,0]=1e8+np.arange(c['n'])%2*1e-7
 if c['scenario']=='negative':x[0,0]=-1
 if c['scenario']=='nan':x[0,0]=np.nan
 if c['scenario']=='inf':x[0,0]=np.inf
 if c['scenario']=='labels':y=y[:-1]
 if c['scenario']=='empty':x=x[:0,:];y=y[:0]
 if c['scenario']=='query_nan':q[0,0]=np.nan
 if c['scenario']=='width':q=q[:,:-1]
 return np.ascontiguousarray(x),np.ascontiguousarray(q),y

def put(f,prefix,a):f.update({prefix+'_shape':a.shape,prefix+'_ptr':[],prefix+'_idx':[],prefix+'_data':a.copy()})

def oracle(c,arrays):
 x,q,y=arrays;scorer=chi2 if c['score'] else f_classif;f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==2:scores,pvalues=scorer(x,y);f.update(scores=scores,pvalues=pvalues)
  else:
   kind=c['kind'];control=c['control']
   if kind==0:m=SelectPercentile(scorer,percentile=control)
   elif kind==1:m=SelectFpr(scorer,alpha=control)
   elif kind==2:m=SelectFdr(scorer,alpha=control)
   elif kind==3:m=SelectFwe(scorer,alpha=control)
   elif kind==4:m=GenericUnivariateSelect(scorer,mode='k_best',param=int(control))
   else:m=SelectKBest(scorer,k=int(control))
   if c['action']==1:train=m.fit_transform(x,y)
   else:m.fit(x,y)
   result=m.transform(q);f.update(scores=m.scores_.copy(),pvalues=m.pvalues_.copy(),metadata=[m.n_features_in_],support=m.get_support(),indices=m.get_support(indices=True)+1)
   names=m.get_feature_names_out();f['names']=[code for name in names for code in [*map(ord,name),0]]
   if c['action']==1:put(f,'train',train)
   put(f,'result',result)
   if np.any(m.get_support()):put(f,'inverse',m.inverse_transform(result))
  f.update(input=x.copy(),query=q.copy(),preserved=[1]);assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()))
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._univariate_selection as source
 import compare_csr_projections as shared
 import sklearn.feature_selection._base as selector_base
 import numpy.lib._function_base_impl as numpy_interp
 from threadpoolctl import threadpool_info
 blas=[r for r in threadpool_info() if "numpy.libs" in r["filepath"]][0]
 assert blas["version"]=="0.3.29" and blas["architecture"]=="SkylakeX" and blas["num_threads"]==1
 import scipy.sparse._csr as scipy_csr
 import scipy.sparse._csc as scipy_csc
 import scipy.sparse._compressed as scipy_compressed
 import scipy.sparse._sparsetools as sparse_kernels
 import scipy.special._ufuncs as probability_kernels
 import sklearn.preprocessing._label as label_source
 import scipy.sparse._base as sparse_base
 import numpy._core._multiarray_umath as numpy_kernels
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__),Path(blas["filepath"]),Path(__file__).with_name("dense_classification_sources.json"),*[Path(m.__file__) for m in [selector_base,numpy_interp,scipy_csr,scipy_csc,scipy_compressed,sparse_kernels,probability_kernels,label_source,sparse_base,numpy_kernels]]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-variance-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);x,q,y=arrays
   lines=[' '.join(str(c[k]) for k in ['kind','score','action','control']),f'{x.shape[0]} {x.shape[1]} {len(y)}',' '.join(map(str,y))]
   lines += [' '.join(format(t,'.17g') for t in row) for row in x]
   lines += [f'{q.shape[0]} {q.shape[1]}']+[' '.join(format(t,'.17g') for t in row) for row in q]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   probability_difference=None;numeric_differences={}
   if error is None and p.returncode==0:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     words=line.split()
     if words and words[0] not in ['BEGIN','END']:
      actual[words[0]]=np.fromstring(next(lines),sep=' ');assert len(actual[words[0]])==int(words[1])
    assert actual.keys()==expected.keys(),(number,actual.keys(),expected.keys())
    for field,wanted in expected.items():
     wanted=np.asarray(wanted).ravel(order='F');value=actual[field];groups+=1
     if field=='pvalues':
      if not np.allclose(value,wanted,rtol=3e-10,atol=1e-300,equal_nan=True):differences.append(field)
      if not np.array_equal(value,wanted,equal_nan=True):
       finite=np.isfinite(value)&np.isfinite(wanted)&(wanted!=0)
       probability_difference=dict(max_relative=float(np.max(np.abs((value[finite]-wanted[finite])/wanted[finite]))) if finite.any() else 0.)
     elif not np.array_equal(value,wanted,equal_nan=True):
      differences.append(field)
      if field=='scores':numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,probability_difference=probability_difference,numeric_differences=numeric_differences,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,blas_reference=blas,probability_tail_tolerance=dict(rtol=3e-10,atol=1e-300,inherited=True),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('Dense classification scores:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
