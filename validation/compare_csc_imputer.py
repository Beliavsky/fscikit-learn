"""CSC SimpleImputer raw statistics, indicators, callable order and owned queries."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.impute import SimpleImputer
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,fit=1,query=1,strategy=0,keep=0,add=0,action=0,marker=np.nan,fill=5.,tail=0,scenario='random',n=12)|kw

def fixtures():
 for seed,style,strategy,keep,add in itertools.product([0,42],[0,1,2],range(5),[0,1],[0,1]):yield config(seed=seed,style=style,strategy=strategy,keep=keep,add=add)
 for scenario,strategy,keep,add in itertools.product(['empty_column','all_missing','zero','negzero','huge'],range(5),[0,1],[0,1]):yield config(scenario=scenario,strategy=strategy,keep=keep,add=add)
 for fit,query,strategy in itertools.product([0,2,3],[0,1,2],[0,1,3,4]):yield config(fit=fit,query=query,strategy=strategy,add=1)
 for strategy,add in itertools.product(range(5),[0,1]):yield config(strategy=strategy,add=add,marker=-999.)
 for tail,strategy,add in itertools.product([1,2,3,4],[0,3,4],[0,1]):yield config(tail=tail,strategy=strategy,add=add)
 for n,strategy in itertools.product([129,257],[0,1,4]):yield config(n=n,strategy=strategy,style=2,add=1)
 for fill,add in itertools.product([np.nan,np.inf,-0.],[0,1]):yield config(strategy=3,fill=fill,add=add)
 for strategy,keep in itertools.product([0,1,2,4],[0,1]):yield config(strategy=strategy,keep=keep,scenario='duplicates',add=1)
 for fit in [1,3]:yield config(fit=fit,scenario='zero')
 for scenario in ['infinite','bad_nan','empty','width','zero_marker','bad_strategy','unfitted']:
  yield config(scenario=scenario)

def inputs(c):
 arrays=[sp.csc_matrix(sparse(3,n,c['style'],c['seed']+i).T) for i,n in enumerate([c['n'],5])]
 for a in arrays:
  a.data[::4]=c['marker']
  if c['scenario'] in ['zero','negzero','huge']:a.data[:]=dict(zero=0.,negzero=-0.,huge=1e308)[c['scenario']]
 if c['scenario']=='empty_column':
  a=arrays[0];start=a.indptr[-2];a=sp.csc_matrix((np.r_[a.data[:start],np.full(a.shape[0],c['marker'])],np.r_[a.indices[:start],np.arange(a.shape[0])],np.r_[a.indptr[:-1],start+a.shape[0]]),shape=a.shape);arrays[0]=a
 if c['scenario']=='all_missing':
  arrays=[sp.csc_matrix((np.full(a.shape[0]*a.shape[1],c['marker']),np.tile(np.arange(a.shape[0]),a.shape[1]),np.arange(a.shape[1]+1)*a.shape[0]),shape=a.shape) for a in arrays]
 if c['scenario']=='duplicates':arrays=[sp.csc_matrix(([2.,np.nan,3.,np.nan,4.],[1,0,1,0,1],[0,5]),shape=(2,1)),sp.csc_matrix(([np.nan,2.,3.],[0,1,0],[0,3]),shape=(2,1))]
 if c['tail']:
  a=arrays[1] if c['tail']==4 else arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,99. if c['tail']==1 else np.nan if c['tail']==3 else np.inf]
 if c['scenario']=='infinite':arrays[0].data[0]=np.inf
 if c['scenario']=='bad_nan':c['marker']=-999.
 if c['scenario']=='empty':arrays[0]=sp.csc_matrix((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='zero_marker':c['marker']=0.
 if c['scenario']=='bad_strategy':c['strategy']=5
 if c['scenario']=='unfitted':c['action']=1
 return arrays

def put(f,prefix,a):
 sparse=sp.issparse(a);f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def oracle(c,arrays):
 calls=0
 def first_value(a):
  nonlocal calls
  calls+=1;return a[0] if len(a) else -777.
 strategy=['mean','median','most_frequent','constant',first_value,'bad'][c['strategy']]
 m=SimpleImputer(strategy=strategy,keep_empty_features=bool(c['keep']),add_indicator=bool(c['add']),missing_values=c['marker'],fill_value=c['fill'])
 x,q=arrays;target=x.toarray() if c['fit']==0 else x.tocsr() if c['fit']==3 else x;f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==1:m.transform(q)
  if c['fit']==2:m.fit_transform(target)
  else:m.fit(target)
  f['statistics']=m.statistics_.copy();f['metadata']=[m.n_features_in_,m.indicator_._n_features if c['add'] else 0]
  f['indicator_features']=m.indicator_.features_+1 if c['add'] else []
  f['names']=[code for name in m.get_feature_names_out() for code in [*map(ord,name),0]]
  if c['action']!=2:
   put(f,'train',m.transform(x));query=q.toarray() if c['query']==0 else q.tocsr() if c['query']==2 else q
   result=m.transform(query)
   if c['query']==2:result=result.tocsr()
   put(f,'result',result)
  put(f,'input',x);put(f,'query',q)
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[calls,1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.impute._base as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-imputer-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['fit','query','strategy','keep','add','action'])+f" {c['marker']:.17g} {c['fill']:.17g}"]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,IndexError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];max_errors={}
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
     if not np.array_equal(value,wanted,equal_nan=True):
      differences.append(field)
      if value.shape==wanted.shape:
       finite=np.isfinite(value)&np.isfinite(wanted);max_errors[field]=float(np.max(abs(value[finite]-wanted[finite]),initial=0))
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,max_abs_errors=max_errors,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('CSC SimpleImputer:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
