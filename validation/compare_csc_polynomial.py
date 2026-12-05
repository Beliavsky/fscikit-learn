"""Exact CSC PolynomialFeatures raw slots and sparse column products."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import PolynomialFeatures
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,lo=0,hi=2,bias=1,interaction=0,fit=1,action=0,tail=0,scenario='random')|kw

def fixtures():
 for seed,style,hi,bias,interaction in itertools.product([0,42],[0,1,2],[0,1,2,3,4,5],[0,1],[0,1]):yield config(seed=seed,style=style,hi=hi,bias=bias,interaction=interaction)
 for lo,hi,bias,interaction in itertools.product([1,2,3,4],[3,4,5],[0,1],[0,1]):
  # Low-degree raw duplicate interaction blocks can contain negative indices
  # before stacking. Canonical input tests degree ranges without unsafe buffers.
  yield config(lo=lo,hi=hi,bias=bias,interaction=interaction,scenario='canonical')
 for scenario,hi,interaction in itertools.product(['zero','negzero','tiny','huge','cancellation','one_feature','one_row'],[2,3,4,5],[0,1]):yield config(scenario=scenario,hi=hi,interaction=interaction)
 for tail,hi in itertools.product([1,2,3,4],[1,2,4]):yield config(tail=tail,hi=hi)
 for fit,hi in itertools.product([0,2,3],[1,2,3,4]):yield config(fit=fit,hi=hi)
 for scenario in ['infinite','nan','empty','width','unfitted']:yield config(scenario=scenario)
 yield config(lo=4,hi=4,interaction=1,bias=0,scenario='canonical')

def inputs(c):
 arrays=[sp.csc_matrix(sparse(3,n,c['style'],c['seed']+i).T) for i,n in enumerate([7,4])]
 for a in arrays:
  if c['scenario'] in ['zero','negzero','tiny','huge']:a.data[:]=dict(zero=0.,negzero=-0.,tiny=1e-200,huge=1e200)[c['scenario']]
  if c['scenario']=='canonical':a.sum_duplicates();a.sort_indices()
  if c['scenario']=='cancellation':
   a.data[:]=np.resize([1e16,1.,-1e16,2.],len(a.data))
 if c['scenario']=='one_feature':arrays=[sp.csc_matrix(([2.,3.,4.],[0,0,1],[0,3]),shape=(3,1)),sp.csc_matrix(([2.,3.],[0,1],[0,2]),shape=(2,1))]
 if c['scenario']=='one_row':arrays=[sp.csc_matrix(([2.,3.,0.,-2.,4.],[0,0,0,0,0],[0,2,3,5]),shape=(1,3)),sp.csc_matrix(([3.,0.,2.],[0,0,0],[0,1,2,3]),shape=(1,3))]
 if c['tail']:
  a=arrays[1] if c['tail']==4 else arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,99. if c['tail']==1 else np.nan if c['tail']==3 else np.inf]
 if c['scenario']=='infinite':arrays[0].data[0]=np.inf
 if c['scenario']=='nan':arrays[0].data[0]=np.nan
 if c['scenario']=='empty':arrays[0]=sp.csc_matrix((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='unfitted':c['action']=1
 return arrays

def put(f,prefix,a):f.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1,prefix+'_idx':a.indices.copy()+1,prefix+'_data':a.data.copy()})

def oracle(c,arrays):
 x,q=arrays;m=PolynomialFeatures(degree=(c['lo'],c['hi']),include_bias=bool(c['bias']),interaction_only=bool(c['interaction']))
 target=x.toarray() if c['fit']==0 else x.tocsr() if c['fit']==3 else x;f={};state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==1:m.transform(q)
  if c['fit']==2:m.fit_transform(target)
  else:m.fit(target)
  put(f,'train',m.transform(x));put(f,'result',m.transform(q));f['metadata']=[m.n_features_in_,m.n_output_features_]
  if m.n_output_features_:
   f['powers_shape']=m.powers_.shape;f['powers']=m.powers_;f['names']=[code for name in m.get_feature_names_out() for code in [*map(ord,name),0]]
  else:f.update(powers_shape=[0,0],powers=[],names=[])
  put(f,'input',x);put(f,'query',q)
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.preprocessing._polynomial as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]};records=[];groups=0
 provenance=Path(__file__).with_name('csc_polynomial_sources.json');metadata=json.loads(provenance.read_text());frozen[str(provenance.resolve())]=sha(provenance)
 for name,item in metadata['sources'].items():
  header=Path(__file__).parent/'results/csc_polynomial/upstream'/name
  assert sha(header)==item['sha256'];frozen[str(header.resolve())]=sha(header)
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-polynomial-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['lo','hi','bias','interaction','fit','action'])]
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
 print('CSC PolynomialFeatures:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
