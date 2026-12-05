"""SelectKBest controls, custom scores and dense/CSR/CSC fitted lifecycle.

Custom and sparse scores/storage/masks are exact; dense scoring and probability
approximations retain the existing generic-selector contracts.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings,functools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import SelectKBest,f_classif,chi2,f_regression
from compare_csr_projections import sparse

def config(**kw):
 c=dict(fit=0,storage=2,action=0,k=2,all=0,qk=2,qall=0,center=1,names=0,has_p=1,seed=0,style=1,n=17,p=4,pattern=0,scenario='random',tail=0)|kw
 if 'qk' not in kw:c['qk']=c['k']
 if 'qall' not in kw:c['qall']=c['all']
 return c

def fixtures():
 for storage,pattern,k,has_p in itertools.product(range(3),range(6),[0,1,2,4,10],[0,1]):
  yield config(storage=storage,pattern=pattern,k=k,has_p=has_p)
 for p,pattern,storage in itertools.product([1,17,129,257,513],[0,1,2],range(3)):
  yield config(p=p,pattern=pattern,storage=storage,k=min(p,7))
 for storage,qk,qall in itertools.product(range(3),[0,1,10],[0,1]):
  yield config(storage=storage,qk=qk,qall=qall,names=1,action=1)
 for fit,storage,style,center in itertools.product([1,2,3],range(3),range(4),range(2)):
  yield config(fit=fit,storage=storage,style=style,center=center,action=1)
 for scenario,storage in itertools.product(['unfitted','negative_k','width','names','query_nan','empty'],range(3)):
  yield config(scenario=scenario,storage=storage)
 for fit,storage,tail in itertools.product([0,1,2,3],range(3),[1,2,3]):
  if storage==2 and fit==1 and tail==1:continue
  yield config(fit=fit,storage=storage,tail=tail)
 for storage in range(3):yield config(storage=storage,all=1,k=-1)

def inputs(c):
 arrays=[sparse(n,c['p'],c['style'],c['seed']+i) for i,n in enumerate([c['n'],5])]
 if c['fit']==2:
  for a in arrays:a.data[a.data<0]*=-1
 if c['storage']!=1:arrays=[a.tocsc() for a in arrays]
 y=np.arange(c['n'])%3*13-7
 if c['fit']==3:y=np.random.RandomState(c['seed']+71).normal(size=c['n'])
 rng=np.random.RandomState(c['seed']+55);scores=rng.normal(size=c['p']);pvalues=np.linspace(.01,1,c['p'])
 if c['pattern']==1:scores[:]=1
 if c['pattern']==2:scores=np.resize([-np.inf,-np.finfo(float).max,np.nan,np.inf,0.,-0.,1.,1.],c['p'])
 if c['pattern']==3:scores[:]=np.nan
 if c['pattern']==4:scores=np.sort(scores)
 if c['pattern']==5:scores=np.sort(np.round(scores))[::-1]
 if c['scenario']=='negative_k':c['k']=-1;c['qk']=-1
 if c['scenario']=='unfitted':c['action']=3
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='names':c['names']=2
 if c['scenario']=='query_nan':arrays[1].data[0]=np.nan
 if c['scenario']=='empty':arrays[1]=arrays[1][:0,:]
 if c['tail']:
  a=arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,{1:99.,2:np.inf,3:np.nan}[c['tail']]]
 return *arrays,y,scores,pvalues

def put(f,prefix,a,dense=False):
 if not dense and not sp.issparse(a):a=sp.csr_matrix(a)
 sparse=sp.issparse(a)
 f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def oracle(c,arrays):
 x,q,y,scores,pvalues=arrays;f={};state=np.random.get_state()
 callback=lambda x,y:(scores.copy(),pvalues.copy()) if c['has_p'] else scores.copy()
 scorer=callback if c['fit']==0 else f_classif if c['fit']==1 else chi2 if c['fit']==2 else functools.partial(f_regression,center=bool(c['center']))
 m=SelectKBest(scorer,k='all' if c['all'] else c['k']);dense=c['storage']==0
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');target=np.ascontiguousarray(x.toarray()) if dense else x;query=np.ascontiguousarray(q.toarray()) if dense else q
  if c['action']==3:m.transform(query)
  if c['fit']==0:
   # fit_scores has no design matrix argument. A Source callback is fitted
   # on a finite placeholder; any requested train projection is separate.
   m.fit(np.zeros((2,c['p'])),[0,1])
   if c['action']==1:train=m.transform(target)
  elif c['action']==1:train=m.fit_transform(target,y)
  else:m.fit(target,y)
  f.update(scores=m.scores_.copy(),pvalues=[] if m.pvalues_ is None else m.pvalues_.copy(),metadata=[m.n_features_in_],fit_support=m.get_support())
  m.k='all' if c['qall'] else c['qk'];f.update(support=m.get_support(),indices=m.get_support(indices=True)+1)
  names=m.get_feature_names_out(None if c['names']==0 else ['v'+str(i) for i in range(c['p']-(c['names']==2))]);f['names']=[code for name in names for code in [*map(ord,name),0]]
  if c['action']==1:put(f,'train',train,dense)
  result=m.transform(query);put(f,'result',result,dense)
  if np.any(m.get_support()):put(f,'inverse',m.inverse_transform(result),dense)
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
   arrays=inputs(c);x,q,y,scores,pvalues=arrays
   lines=[' '.join(str(c[k]) for k in ['fit','storage','action','k','all','qk','qall','center','names','has_p','p']),' '.join(format(t,'.17g') for t in scores),' '.join(format(t,'.17g') for t in pvalues),str(len(y)),' '.join(format(t,'.17g') for t in y)]
   for a0 in [x,q]:lines += [f'{a0.shape[0]} {a0.shape[1]} {len(a0.data)} {len(a0.indptr)}',' '.join(map(str,a0.indptr+1)),' '.join(map(str,a0.indices+1)),' '.join(format(x0,'.17g') for x0 in a0.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   probability_difference=None;dense_score_difference=None;numeric_differences={}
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
     elif field=='scores' and c['storage']==0 and c['fit']!=0:
      if not np.array_equal(value,wanted,equal_nan=True):
       finite=np.isfinite(value)&np.isfinite(wanted)
       dense_score_difference=dict(max_scaled=float(np.max(np.abs(value[finite]-wanted[finite])/(1+np.abs(wanted[finite])))) if finite.any() else 0.)
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-8,equal_nan=True):
       differences.append(field);numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(value,wanted,equal_nan=True):
      differences.append(field)
      if field=='scores':numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,probability_difference=probability_difference,dense_score_difference=dense_score_difference,numeric_differences=numeric_differences,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,dense_score_tolerance=dict(rtol=3e-8,atol=3e-8,inherited=True),probability_tail_tolerance=dict(rtol=3e-10,atol=1e-300,inherited=True),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('SelectKBest:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
