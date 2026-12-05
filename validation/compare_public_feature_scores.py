"""Public score-only f_classif/chi2/f_regression dense/CSR/CSC adapters.

Classification/sparse regression scores and buffers are strict. Dense regression
retains its existing paired-kernel numerical contract, reported explicitly.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import f_classif,chi2,f_regression
from compare_csr_projections import sparse

def config(**kw):return dict(family=0,storage=0,center=1,finite=1,seed=0,style=1,n=17,p=4,classes=3,scenario='random',tail=0)|kw

def fixtures():
 for family,storage,style,center,seed in itertools.product(range(3),range(3),range(4),range(2),[0,42]):
  yield config(family=family,storage=storage,style=style,center=center,seed=seed)
 for n,p,family,storage in itertools.product([1,2,8,129,257],[1,3],range(3),range(3)):
  yield config(n=n,p=p,family=family,storage=storage,classes=min(3,n))
 for scenario,family,storage in itertools.product(['zero','constant','separate','negative','labels','empty','nan','inf'],range(3),range(3)):
  yield config(scenario=scenario,family=family,storage=storage)
 for storage,center,finite in itertools.product(range(3),range(2),range(2)):
  yield config(family=2,storage=storage,center=center,finite=finite,scenario='zero')
 for family,storage,tail in itertools.product(range(3),range(3),[1,2,3]):
  if family==0 and storage==2 and tail==1:continue
  yield config(family=family,storage=storage,tail=tail)

def inputs(c):
 x=sparse(c['n'],c['p'],c['style'],c['seed'])
 if c['family']==1:x.data[x.data<0]*=-1
 y=np.arange(c['n'])%c['classes']*13-7
 if c['family']==2:y=np.random.RandomState(c['seed']+71).normal(size=c['n'])
 if c['scenario'] in ['zero','constant','separate']:
  a=np.zeros(x.shape) if c['scenario']=='zero' else np.ones(x.shape)*2
  if c['scenario']=='separate':a[:,0]=y+8
  x=sp.csr_matrix(a)
 if c['scenario']=='negative':x.data[0]=-1
 if c['storage']!=1:x=x.tocsc()
 if c['scenario']=='labels':y=y[:-1]
 if c['scenario']=='empty':x=x[:0,:];y=y[:0]
 if c['scenario'] in ['nan','inf']:x.data[0]=np.nan if c['scenario']=='nan' else np.inf
 if c['tail']:
  x.indices=np.r_[x.indices,0];x.data=np.r_[x.data,{1:99.,2:np.inf,3:np.nan}[c['tail']]]
 return x,y

def oracle(c,arrays):
 x,y=arrays;state=np.random.get_state();target=np.ascontiguousarray(x.toarray()) if c['storage']==0 else x
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['family']==0:scores=f_classif(target,y)[0]
  elif c['family']==1:scores=chi2(target,y)[0]
  else:scores=f_regression(target,y,center=bool(c['center']),force_finite=bool(c['finite']))[0]
 assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()))
 return dict(scores=scores,paired=scores.copy(),input_shape=x.shape,input_ptr=x.indptr.copy()+1,input_idx=x.indices.copy()+1,input_data=x.data.copy(),preserved=[1])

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
   arrays=inputs(c);x,y=arrays
   lines=[' '.join(str(c[k]) for k in ['family','storage','center','finite']),str(len(y)),' '.join(format(t,'.17g') for t in y),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(t,'.17g') for t in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   dense_difference=None;numeric_differences={}
   if error is None and p.returncode==0:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     words=line.split()
     if words and words[0] not in ['BEGIN','END']:
      actual[words[0]]=np.fromstring(next(lines),sep=' ');assert len(actual[words[0]])==int(words[1])
    assert actual.keys()==expected.keys(),(number,actual.keys(),expected.keys())
    if not np.array_equal(actual['scores'],actual['paired'],equal_nan=True):differences.append('paired native mismatch')
    zero=actual['scores']==0
    if not np.array_equal(np.signbit(actual['scores'][zero]),np.signbit(actual['paired'][zero])):differences.append('paired native zero signs')
    for field,wanted in expected.items():
     wanted=np.asarray(wanted).ravel(order='F');value=actual[field];groups+=1
     if field in ['scores','paired'] and c['family']==2 and c['storage']==0:
      if not np.array_equal(value,wanted,equal_nan=True):
       finite_mask=np.isfinite(value)&np.isfinite(wanted);dense_difference=dict(max_scaled=float(np.max(np.abs(value[finite_mask]-wanted[finite_mask])/(1+np.abs(wanted[finite_mask])))) if finite_mask.any() else 0.)
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-8,equal_nan=True):
       differences.append(field);numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(value,wanted,equal_nan=True):
      differences.append(field)
      if field in ['scores','paired']:numeric_differences[field]=dict(actual=value.tolist(),expected=wanted.tolist())
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,dense_difference=dense_difference,numeric_differences=numeric_differences,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,dense_regression_tolerance=dict(rtol=3e-8,atol=3e-8,inherited=True),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('Public feature scores:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
