"""Five univariate selectors: exact dense/CSR/CSC projection and inverse contracts.

Scores are supplied through Source custom callbacks / native fit_scores. This
suite checks selector projection independently of statistical score generation.
"""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import SelectPercentile,SelectFpr,SelectFdr,SelectFwe,GenericUnivariateSelect
from compare_csr_projections import sparse

def config(**kw):
 c=dict(kind=4,mode=4,query=2,action=0,names=0,p=4,control=2.,qcontrol=2.,seed=0,style=1,pattern=0,tail=0,scenario='random')|kw
 if 'qcontrol' not in kw:c['qcontrol']=c['control']
 return c

def fixtures():
 for kind,query,style,seed in itertools.product(range(5),range(3),range(4),[0,42]):
  yield config(kind=kind,query=query,style=style,seed=seed,control=50. if kind==0 else 2. if kind==4 else .05)
 for mode,pattern,query in itertools.product(range(5),range(10),range(3)):
  yield config(mode=mode,pattern=pattern,query=query,control=50. if mode==0 else 2. if mode==4 else .05)
 for control,pattern,query in itertools.product([25.,75.,100./3.],range(10),range(3)):
  yield config(mode=0,pattern=pattern,query=query,control=control)
 for kind,query in itertools.product(range(5),range(3)):
  for control in [0.,100. if kind==0 else 4. if kind==4 else 1.]:yield config(kind=kind,query=query,control=control)
  yield config(kind=kind,query=query,control=50. if kind==0 else 2. if kind==4 else .05,qcontrol=100. if kind==0 else 4. if kind==4 else 1.,names=1)
 for kind,query,tail in itertools.product(range(5),range(3),[1,2,3]):
  yield config(kind=kind,query=query,tail=tail,control=50. if kind==0 else 2. if kind==4 else .05)
 for scenario,query in itertools.product(['nan','inf','empty','width','names','unfitted'],range(3)):
  yield config(scenario=scenario,query=query)
 for query,scenario in itertools.product(range(3),['random','nan','inf','empty','width']):
  yield config(action=2,query=query,scenario=scenario)

def scores_for(c):
 scores=np.array([1.,4.,4.,0.]);pvalues=np.array([.01,.02,.04,.2])
 if c['pattern']==1:scores[:]=[-np.inf,np.nan,np.inf,1.];pvalues[:]=[0,np.nan,.5,1.]
 if c['pattern']==2:scores[:]=0;pvalues[:]=1
 if c['pattern']==3:pvalues[:]=[.0125,.025,.0375,.05]
 if c['pattern']==4:scores[:]=[-np.finfo(float).max,-np.finfo(float).max,np.finfo(float).max,1.]
 if c['pattern']==5:scores[:]=[-np.finfo(float).max,np.finfo(float).max,np.finfo(float).max,np.finfo(float).max]
 if c['pattern']==6:scores[:]=[-np.inf,-np.inf,np.inf,np.inf]
 if c['pattern']==7:scores[:]=[-np.finfo(float).max,-np.finfo(float).max,np.finfo(float).max,np.finfo(float).max]
 if c['pattern']==8:scores[:]=-np.inf
 if c['pattern']==9:scores[:]=np.inf
 return scores,pvalues

def model_for(c,scores,pvalues):
 callback=lambda x,y:(scores.copy(),pvalues.copy())
 kind=c['kind'];control=c['control']
 if kind==0:return SelectPercentile(callback,percentile=control)
 if kind==1:return SelectFpr(callback,alpha=control)
 if kind==2:return SelectFdr(callback,alpha=control)
 if kind==3:return SelectFwe(callback,alpha=control)
 return GenericUnivariateSelect(callback,mode=['percentile','fpr','fdr','fwe','k_best'][c['mode']],param=int(control) if c['mode']==4 else control)

def inputs(c):
 scores,pvalues=scores_for(c);p=c['p']
 if c['action']==2:
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');m=model_for(c,scores,pvalues).fit(np.zeros((2,p)),[0,1]);p=int(m.get_support().sum())
 if c['scenario']=='width':p+=1
 q=sp.csc_matrix(sparse(p,5,c['style'],c['seed']).T)
 if c['query']==1:q=q.tocsr()
 if c['scenario']=='empty':q=q[:0,:]
 if c['scenario'] in ['nan','inf']:q.data[0]=np.nan if c['scenario']=='nan' else np.inf
 if c['tail']:
  q.indices=np.r_[q.indices,0];q.data=np.r_[q.data,99. if c['tail']==1 else np.inf if c['tail']==2 else np.nan]
 if c['scenario']=='names':c['names']=2
 if c['scenario']=='unfitted':c['action']=1
 return q,scores,pvalues

def put(f,prefix,a):
 sparse=sp.issparse(a);f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def oracle(c,arrays):
 q,scores,pvalues=arrays;m=model_for(c,scores,pvalues);f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==1:m.transform(q)
  m.fit(np.zeros((2,c['p'])),[0,1]);f.update(scores=m.scores_.copy(),pvalues=m.pvalues_.copy(),metadata=[m.n_features_in_],fit_support=m.get_support())
  setattr(m,'percentile' if c['kind']==0 else 'param' if c['kind']==4 else 'alpha',int(c['qcontrol']) if c['kind']==4 and c['mode']==4 else c['qcontrol'])
  f.update(support=m.get_support(),indices=m.get_support(indices=True)+1)
  names=m.get_feature_names_out(None if c['names']==0 else ['v'+str(i) for i in range(c['p']-(c['names']==2))])
  f['names']=[code for name in names for code in [*map(ord,name),0]]
  query=np.ascontiguousarray(q.toarray()) if c['query']==0 else q
  if c['action']==2:put(f,'inverse',m.inverse_transform(query))
  else:
   result=m.transform(query)
   if c['query']!=0 and not sp.issparse(result):result=sp.csr_matrix(result)
   put(f,'result',result)
   if np.any(m.get_support()):put(f,'inverse',m.inverse_transform(result))
  put(f,'query',q)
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
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__),*[Path(m.__file__) for m in [selector_base,numpy_interp,scipy_csr,scipy_csc,scipy_compressed,sparse_kernels]]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-variance-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);q,scores,pvalues=arrays
   lines=[' '.join(str(c[k]) for k in ['kind','query','action','mode','names','p']),f"{c['control']:.17g} {c['qcontrol']:.17g}",' '.join(format(x,'.17g') for x in scores),' '.join(format(x,'.17g') for x in pvalues),f'{q.shape[0]} {q.shape[1]} {len(q.data)} {len(q.indptr)}',' '.join(map(str,q.indptr+1)),' '.join(map(str,q.indices+1)),' '.join(format(x,'.17g') for x in q.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and p.returncode==0:
    actual={};lines=iter(out.read_text().splitlines())
    for line in lines:
     words=line.split()
     if words and words[0] not in ['BEGIN','END']:
      actual[words[0]]=np.fromstring(next(lines),sep=' ');assert len(actual[words[0]])==int(words[1])
    assert actual.keys()==expected.keys(),(number,actual.keys(),expected.keys())
    for field,wanted in expected.items():
     wanted=np.asarray(wanted).ravel(order='F');value=actual[field];groups+=1
     if not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('Sparse univariate:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
