"""Sparse regression correlations, F scores and selector lifecycle.

New raw numerical/statistical fields, masks and sparse storage are exact;
probability tails retain the existing approximation tolerance.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings,functools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import SelectPercentile,SelectFpr,SelectFdr,SelectFwe,GenericUnivariateSelect,r_regression,f_regression
from compare_csr_projections import sparse

def config(**kw):return dict(kind=4,storage=0,center=1,finite=1,action=0,names=0,control=2,seed=0,style=1,n=17,p=4,scenario='random',tail=0)|kw

def fixtures():
 for kind,storage,center,style,seed in itertools.product(range(5),range(2),range(2),range(4),[0,42]):
  yield config(kind=kind,storage=storage,center=center,style=style,seed=seed,action=int(seed==42),control=50 if kind==0 else 2 if kind==4 else .05)
 for n,p,storage,center,finite in itertools.product([1,2,8,17,129,257,513],[1,3],range(2),range(2),range(2)):
  yield config(n=n,p=p,storage=storage,center=center,finite=finite,action=2)
 for scenario,storage,center,finite in itertools.product(['zero','constant','target_constant','perfect','negative_perfect','near_perfect','large_offset','huge','tiny','y_huge','y_sum_overflow','y_tiny','unsorted','negative_zero'],range(2),range(2),range(2)):
  yield config(scenario=scenario,storage=storage,center=center,finite=finite,action=2)
 for scenario,storage in itertools.product(['labels','empty','nan','inf','y_nan','y_inf','query_nan','width','names'],range(2)):
  yield config(scenario=scenario,storage=storage)
 for tail,storage,action in itertools.product([1,2,3,4],range(2),[0,2]):
  yield config(tail=tail,storage=storage,action=action)

def inputs(c):
 arrays=[sparse(n,c['p'],c['style'],c['seed']+i) for i,n in enumerate([c['n'],5])]
 y=np.random.RandomState(c['seed']+71).normal(size=c['n'])
 if c['scenario'] in ['zero','constant','perfect','negative_perfect','near_perfect','large_offset','negative_zero']:
  values=arrays[0].toarray()
  if c['scenario']=='zero':values[:]=0
  if c['scenario']=='constant':values[:]=2
  if c['scenario']=='large_offset':values+=1e12
  if c['scenario']=='negative_zero':values[:]=-0.;y[:]=-0.
  if c['scenario'] in ['perfect','negative_perfect','near_perfect']:
   values[:,0]=np.arange(c['n'])-c['n']//2;y=values[:,0].copy()
   if c['scenario']=='negative_perfect':y=-y
   if c['scenario']=='near_perfect':y[0]+=1e-7
  arrays[0]=sp.csr_matrix(values)
 if c['scenario']=='target_constant':y[:]=2
 if c['scenario']=='huge':arrays[0].data*=1e200
 if c['scenario']=='tiny':arrays[0].data*=1e-200
 if c['scenario']=='y_huge':y*=1e200
 if c['scenario']=='y_sum_overflow':y[:]=1e308
 if c['scenario']=='y_tiny':y*=1e-200
 if c['storage']==1:arrays=[a.tocsc() for a in arrays]
 if c['scenario']=='unsorted' and c['storage']==1:
  for a in arrays:
   for j in range(a.shape[1]):
    first,last=a.indptr[j:j+2];a.indices[first:last]=a.indices[first:last][::-1];a.data[first:last]=a.data[first:last][::-1]
 if c['scenario']=='labels':y=y[:-1]
 if c['scenario']=='empty':arrays[0]=arrays[0][:0,:];y=y[:0]
 if c['scenario'] in ['nan','inf']:arrays[0].data[0]=np.nan if c['scenario']=='nan' else np.inf
 if c['scenario'] in ['y_nan','y_inf']:y[0]=np.nan if c['scenario']=='y_nan' else np.inf
 if c['scenario']=='query_nan':arrays[1].data[0]=np.nan
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='names':c['names']=2
 if c['tail']:
  a=arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,{1:99.,2:np.inf,3:np.nan,4:-1.}[c['tail']]]
 return *arrays,y

def put(f,prefix,a):
 if not sp.issparse(a):a=sp.csr_matrix(a)
 f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1,prefix+'_idx':a.indices.copy()+1,prefix+'_data':a.data.copy()})

def oracle(c,arrays):
 x,q,y=arrays;center=bool(c['center']);finite=bool(c['finite']);f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');f['correlation']=r_regression(x,y,center=center,force_finite=finite)
  if c['action']==2:
   scores,pvalues=f_regression(x,y,center=center,force_finite=finite);f.update(scores=scores,pvalues=pvalues)
  else:
   scorer=functools.partial(f_regression,center=center);control=c['control'];kind=c['kind']
   if kind==0:m=SelectPercentile(scorer,percentile=control)
   elif kind==1:m=SelectFpr(scorer,alpha=control)
   elif kind==2:m=SelectFdr(scorer,alpha=control)
   elif kind==3:m=SelectFwe(scorer,alpha=control)
   else:m=GenericUnivariateSelect(scorer,mode='k_best',param=int(control))
   if c['action']==1:train=m.fit_transform(x,y)
   else:m.fit(x,y)
   result=m.transform(q)
   f.update(scores=m.scores_,pvalues=m.pvalues_,metadata=[m.n_features_in_],support=m.get_support(),indices=m.get_support(indices=True)+1)
   names=m.get_feature_names_out(None if c['names']==0 else ['v'+str(i) for i in range(c['p']-(c['names']==2))]);f['names']=[code for name in names for code in [*map(ord,name),0]]
   if c['action']==1:put(f,'train',train)
   put(f,'result',result)
   if np.any(m.get_support()):put(f,'inverse',m.inverse_transform(result))
  put(f,'input',x);put(f,'query',q)
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._univariate_selection as source
 import compare_csr_projections as shared
 import sklearn.feature_selection._base as selector_base
 import numpy.lib._function_base_impl as numpy_interp
 import scipy.sparse._csr as scipy_csr
 import scipy.sparse._csc as scipy_csc
 import scipy.sparse._compressed as scipy_compressed
 import scipy.sparse._sparsetools as sparse_kernels
 import scipy.special._ufuncs as probability_kernels
 import sklearn.preprocessing._label as label_source
 import scipy.sparse._base as sparse_base
 import numpy._core._multiarray_umath as numpy_kernels
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__),*[Path(m.__file__) for m in [selector_base,numpy_interp,scipy_csr,scipy_csc,scipy_compressed,sparse_kernels,probability_kernels,label_source,sparse_base,numpy_kernels]]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-variance-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);x,q,y=arrays
   lines=[' '.join(str(c[k]) for k in ['kind','storage','center','finite','action','names','control']),str(len(y)),' '.join(format(t,'.17g') for t in y)]
   for a0 in [x,q]:lines += [f'{a0.shape[0]} {a0.shape[1]} {len(a0.data)} {len(a0.indptr)}',' '.join(map(str,a0.indptr+1)),' '.join(map(str,a0.indices+1)),' '.join(format(x0,'.17g') for x0 in a0.data)]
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
      if field in ['correlation','scores']:numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,probability_difference=probability_difference,numeric_differences=numeric_differences,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,probability_tail_tolerance=dict(rtol=3e-10,atol=1e-300,inherited=True),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('Sparse regression selection:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
