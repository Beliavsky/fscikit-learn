"""VarianceThreshold dense/CSR/CSC statistics and sparse selector contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_selection import VarianceThreshold
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,fit=2,query=2,action=0,threshold=0.,qthreshold=0.,tail=0,scenario='random',n=12,p=3)|kw

def fixtures():
 for seed,style,fit,query,threshold in itertools.product([0,42],[0,1,2,3],[0,1,2,3],[0,1,2],[0.,.1]):yield config(seed=seed,style=style,fit=fit,query=query,threshold=threshold,qthreshold=threshold)
 for scenario,fit,threshold in itertools.product(['missing','all_nan','constant','huge','tiny','near_constant'],[0,1,2],[0.,.1]):yield config(scenario=scenario,fit=fit,threshold=threshold,qthreshold=threshold)
 for tail,fit,threshold in itertools.product([1,2,3,4],[1,2],[0.,.1]):yield config(tail=tail,fit=fit,threshold=threshold,qthreshold=threshold)
 for value in [np.inf,np.nan,1e30,-1.]:yield config(qthreshold=value)
 for fit in [0,1,2]:yield config(fit=fit,scenario='query_inf',action=2)
 for n in [129,257]:yield config(n=n,p=1,fit=0,scenario='missing')
 for scenario in ['fit_inf','empty','width','bad_threshold','nan_threshold','unfitted','single']:
  yield config(scenario=scenario)

def inputs(c):
 arrays=[sp.csc_matrix(sparse(c['p'],n,c['style'],c['seed']+i).T) for i,n in enumerate([c['n'],5])]
 for a in arrays:
  if c['scenario']=='missing':a.data[::4]=np.nan
  if c['scenario'] in ['all_nan','constant','huge','tiny','near_constant']:a.data[:]=dict(all_nan=np.nan,constant=2.,huge=1e200,tiny=1e-200,near_constant=1e10)[c['scenario']]
 if c['scenario'] in ['all_nan','constant','near_constant']:
  value=dict(all_nan=np.nan,constant=2.,near_constant=1e10)[c['scenario']]
  arrays=[sp.csc_matrix(np.full(a.shape,value)) for a in arrays]
  if c['scenario']=='near_constant':arrays[0].data[0]+=1e-5
 if c['tail']:
  a=arrays[1] if c['tail']==4 else arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,99. if c['tail']==1 else np.nan if c['tail']==3 else np.inf]
 if c['scenario']=='query_inf':arrays[1].data[0]=np.inf
 if c['scenario']=='fit_inf':arrays[0].data[0]=np.inf
 if c['scenario']=='empty':arrays[0]=sp.csc_matrix((0,c['p']))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='bad_threshold':c['threshold']=-1.
 if c['scenario']=='nan_threshold':c['threshold']=np.nan
 if c['scenario']=='unfitted':c['action']=1
 if c['scenario']=='single':arrays[0]=arrays[0][:1,:]
 return arrays

def put(f,prefix,a):
 sparse=sp.issparse(a);f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def oracle(c,arrays):
 x,q=arrays;m=VarianceThreshold(c['threshold']);target=np.ascontiguousarray(x.toarray()) if c['fit']==0 else x.tocsr() if c['fit']==1 else x
 f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==1:m.transform(q)
  if c['fit']==3:m.fit_transform(target)
  else:m.fit(target)
  f.update(variances=m.variances_.copy(),metadata=[m.n_features_in_],fit_support=m.get_support())
  m.threshold=c['qthreshold'];f.update(support=m.get_support(),indices=m.get_support(indices=True)+1,names=[code for name in m.get_feature_names_out() for code in [*map(ord,name),0]])
  query=np.ascontiguousarray(q.toarray()) if c['query']==0 else q.tocsr() if c['query']==1 else q
  result=m.transform(query)
  if c['query']!=0 and not sp.issparse(result):result=sp.csr_matrix(result)
  put(f,'result',result)
  if np.any(m.get_support()) and c['action']!=2:put(f,'inverse',m.inverse_transform(result))
  put(f,'input',x);put(f,'query',q)
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._variance_threshold as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-variance-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['fit','query','action'])+f" {c['threshold']:.17g} {c['qthreshold']:.17g}"]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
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
 print('Sparse VarianceThreshold:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
