"""Exact CSC normalization and all-format Binarizer fit-validation audit."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import Normalizer,Binarizer,normalize
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,action=0,kind=1,axis=1,rn=0,storage=2,threshold=0.,tail=0,scenario='random')|kw

def fixtures():
 for seed,style,kind,axis,rn in itertools.product([0,42],[0,1,2,3],range(3),[0,1],[0,1]):yield config(seed=seed,style=style,kind=kind,axis=axis,rn=rn)
 for seed,style,kind,action in itertools.product([0,42],[0,1,2,3],range(3),[2,3,4,5]):yield config(seed=seed,style=style,kind=kind,action=action)
 for seed,style,kind,rn in itertools.product([0,42],[0,1,2,3],range(3),[0,1]):yield config(seed=seed,style=style,kind=kind,rn=rn,action=1,axis=0)
 for scenario,kind,axis in itertools.product(['zero','negzero','huge','tiny','missing','infinite','empty','overflow','sorting'],range(3),[0,1]):yield config(scenario=scenario,kind=kind,axis=axis,rn=int(kind==2))
 for tail,action,axis in itertools.product([1,2,3,4],[0,1,2,3,4,5],[0,1]):yield config(tail=tail,action=action,axis=axis,kind=2,rn=int(action<2))
 for threshold,storage in itertools.product([np.nan,np.inf,-np.inf,-1.,0.],[0,1,2]):yield config(action=6,threshold=threshold,storage=storage)
 for scenario in ['width','bad_norm','bad_axis']:
  yield config(scenario=scenario,action=5 if scenario=='width' else 0)

def inputs(c):
 arrays=[sparse(3,n,c['style'],c['seed']+i).T for i,n in enumerate([12,5])]
 if c['seed']==0:arrays=[sp.csc_array(a) for a in arrays]
 for a in arrays:
  if c['scenario'] in ['zero','negzero','huge','tiny','missing','infinite']:a.data[:]=dict(zero=0.,negzero=-0.,huge=np.finfo(float).max,tiny=1e-310,missing=np.nan,infinite=np.inf)[c['scenario']]
 if c['scenario']=='overflow':arrays=[sp.csc_array(([1e308,1e308],[0,0],[0,2]),shape=(2,1)),sp.csc_array([[2.],[3.]])]
 if c['scenario']=='sorting':arrays=[sp.csc_array((np.tile([1e16,1.,-1e16,2.],8),np.tile([2,0,2,1],8),[0,32]),shape=(4,1)),sp.csc_array([[2.],[3.]])]
 if c['scenario']=='empty':arrays[0]=sp.csc_array((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='bad_norm':c['kind']=3
 if c['scenario']=='bad_axis':c['axis']=2
 if c['tail']:
  target=arrays[1] if c['tail']==4 else arrays[0];target.indices=np.r_[target.indices,0];target.data=np.r_[target.data,99. if c['tail']==1 else np.nan if c['tail']==3 else np.inf]
 return arrays

def put(fields,prefix,a):fields.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1,prefix+'_idx':a.indices.copy()+1,prefix+'_data':a.data.copy()})

def oracle(c,arrays):
 x,q=arrays;norm=['l1','l2','max','bad'][c['kind']];m=Normalizer(norm=norm);f={};state=np.random.get_state();action=c['action'];scales=[];features=0
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if action in [0,1]:
   result=normalize(x,norm=norm,axis=c['axis'] if action==0 else 0,return_norm=bool(c['rn']))
   if c['rn']:z,scales=result
   else:z=result
   if action==0:z=z.tocsr()
  elif action==2:z=m.fit_transform(x);features=m.n_features_in_
  elif action==3:m.fit(x);z=x.tocsr();features=m.n_features_in_
  elif action==4:z=m.transform(q)
  elif action==5:m.fit(x);z=m.transform(q);features=m.n_features_in_
  elif action==6:
   target=x.toarray() if c['storage']==0 else x.tocsr() if c['storage']==1 else x
   m=Binarizer(threshold=c['threshold']);m.fit(target);z=x.tocsr();features=m.n_features_in_
  put(f,'result',z);put(f,'input',x);put(f,'query',q);f['norms']=scales;f['metadata']=[features]
  assert features==0 or np.array_equal(m.get_feature_names_out(),[f'x{i}' for i in range(features)])
  assert all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()));f['preserved']=[1,1]
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.preprocessing._data as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(shared.__file__)]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-normalize-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['action','kind','axis','rn','storage'])+f" {c['threshold']:.17g}"]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError,NotImplementedError) as e:error=str(e)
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
 print('CSC normalization:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
