"""Exact CSC Binarizer, copied/in-place binarize and dummy column audit."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import Binarizer,binarize,add_dummy_feature
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,action=0,threshold=0.,amount=1.,tail=0,scenario='random')|kw

def fixtures():
 for seed,style,action,t in itertools.product([0,42],[0,1,2,3],range(7),[0.,.5,2.,-1.]):yield config(seed=seed,style=style,action=action,threshold=t)
 for tail,action in itertools.product([1,2,3,4],range(7)):yield config(tail=tail,action=action)
 for scenario,action in itertools.product(['zero','huge','missing','infinite','empty'],range(7)):yield config(scenario=scenario,action=action)
 for amount in [0.,-0.,-2.,np.finfo(float).max,np.inf,np.nan]:yield config(action=5,amount=amount)
 for threshold,action in itertools.product([np.inf,np.nan,-np.inf],[0,1,2,3,4,6]):yield config(action=action,threshold=threshold)
 yield config(action=6,scenario='width')

def inputs(c):
 arrays=[sparse(3,n,c['style'],c['seed']+i).T for i,n in enumerate([12,5])]
 if c['seed']==0:arrays=[sp.csc_array(a) for a in arrays]
 for a in arrays:
  if c['scenario'] in ['zero','huge','missing','infinite']:a.data[:]=dict(zero=0.,huge=np.finfo(float).max,missing=np.nan,infinite=np.inf)[c['scenario']]
 if c['scenario']=='empty':arrays[0]=sp.csc_array((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['tail']:
  target=arrays[1] if c['tail']==4 else arrays[0];target.indices=np.r_[target.indices,0];target.data=np.r_[target.data,99. if c['tail']==1 else np.nan if c['tail']==3 else np.inf]
 return arrays

def put(fields,prefix,a):fields.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1,prefix+'_idx':a.indices.copy()+1,prefix+'_data':a.data.copy()})

def oracle(c,arrays):
 x,q=arrays;m=Binarizer(threshold=c['threshold']);f={};state=np.random.get_state()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');action=c['action']
  if action==0:z=binarize(x,threshold=c['threshold'])
  elif action==1:z=binarize(x,threshold=c['threshold'],copy=False)
  elif action==2:z=m.fit_transform(x)
  elif action==3:m.fit(x);z=x
  elif action==4:z=m.transform(q)
  elif action==5:z=add_dummy_feature(x,c['amount'])
  elif action==6:m.fit(x);z=m.transform(q)
  put(f,'result',z);put(f,'input',x);put(f,'query',q)
  n=getattr(m,'n_features_in_',0);f['metadata']=[n]
  assert n==0 or np.array_equal(m.get_feature_names_out(),[f'x{i}' for i in range(n)])
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1,1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.preprocessing._data as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-binary-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',f"{c['action']} {c['threshold']:.17g} {c['amount']:.17g}"]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError) as e:error=str(e)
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
 print('CSC binary preprocessing:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
