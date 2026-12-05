"""CSC quantile state, seeded raw-column sampling, typed formats and normal rounding."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import QuantileTransformer,quantile_transform
from compare_csr_projections import sparse

def config(**kw):return dict(seed=0,style=1,fit=1,query=1,nq=3,subsample=0,ignore=0,normal=0,axis=0,action=0,scenario='random',tail=0)|kw

def fixtures():
 for seed,style,ignore,normal,subsample,axis in itertools.product([0,42],[0,1,2],[0,1],[0,1],[0,4,10],[0,1]):
  yield config(seed=seed,style=style,ignore=ignore,normal=normal,subsample=subsample,axis=axis)
 for fit,query,normal,axis in itertools.product([0,2],[0,1],[0,1],[0,1]):yield config(fit=fit,query=query,normal=normal,axis=axis)
 for scenario,ignore,normal,axis in itertools.product(['zero','allnan','missing','huge','constant'],[0,1],[0,1],[0,1]):yield config(scenario=scenario,ignore=ignore,normal=normal,axis=axis)
 for tail,axis,action in itertools.product([1,2,3,4,5],[0,1],[0,1]):yield config(tail=tail,axis=axis,action=action)
 for ignore,axis in itertools.product([0,1],[0,1]):yield config(ignore=ignore,axis=axis,scenario='duplicates')
 for nq in [1,2,20]:yield config(nq=nq,ignore=1)
 for scenario in ['negative','fit_inf','query_inf','empty','width','bad_nq','bad_sample','bad_distribution','unfitted','bad_axis']:
  yield config(scenario=scenario)

def inputs(c):
 arrays=[sparse(3,n,c['style'],c['seed']+i).T for i,n in enumerate([12,5])]
 if c['seed']==0:arrays=[sp.csc_array(x) for x in arrays]
 for x in arrays:
  if not c['ignore']:x.data=abs(x.data)
  if c['scenario'] in ['zero','allnan','huge','constant']:x.data[:]=dict(zero=0.,allnan=np.nan,huge=1e308,constant=2.)[c['scenario']]
  if c['scenario']=='missing':x.data[::3]=np.nan
 if c['tail']:
  target=arrays[1] if c['tail']==4 else arrays[0]
  target.indices=np.r_[target.indices,0];target.data=np.r_[target.data,99. if c['tail']==1 else np.nan if c['tail']==2 else -1. if c['tail']==5 else np.inf]
 if c['scenario']=='duplicates':arrays=[sp.csc_array(([1.,2.,3.],[0,0,0],[0,3]),shape=(2,1)),sp.csc_array([[1.],[2.]])]
 if c['scenario']=='negative':arrays[0].data[0]=-1.
 if c['scenario']=='fit_inf':arrays[0].data[0]=np.inf
 if c['scenario']=='query_inf':arrays[1].data[0]=np.inf
 if c['scenario']=='empty':arrays[0]=sp.csc_array((0,3))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='bad_nq':c['nq']=0
 if c['scenario']=='bad_sample':c['subsample']=2
 if c['scenario']=='bad_distribution':c['normal']=2
 if c['scenario']=='unfitted':c['action']=2
 if c['scenario']=='bad_axis':c['axis']=2
 return arrays

def put(fields,prefix,x):
 sparse=sp.issparse(x);fields.update({prefix+'_shape':x.shape,prefix+'_ptr':x.indptr.copy()+1 if sparse else [],prefix+'_idx':x.indices.copy()+1 if sparse else [],prefix+'_data':x.data.copy() if sparse else x.copy()})

def oracle(c,arrays):
 distribution=['uniform','normal','bad'][c['normal']]
 kw=dict(n_quantiles=c['nq'],subsample=c['subsample'] or None,random_state=c['seed'],ignore_implicit_zeros=bool(c['ignore']),output_distribution=distribution)
 x,q=[a if k else a.toarray() for a,k in zip(arrays,[c['fit'],c['query']])];f={};m=QuantileTransformer(**kw)
 fingerprint=lambda:[(a.indptr.tobytes(),a.indices.tobytes(),a.data.tobytes()) for a in arrays]
 before=fingerprint();state=np.random.get_state()
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['action']==2:m.transform(q)
  if c['action']!=1:
   if c['fit']==2:m.fit_transform(x)
   else:m.fit(x)
   f.update(quantiles=m.quantiles_.copy(),references=m.references_.copy(),metadata=[m.n_quantiles_,m.n_features_in_])
   mapped=m.transform(q);put(f,'mapped',mapped);put(f,'inverse',m.inverse_transform(mapped))
  free=quantile_transform(arrays[0],axis=c['axis'],**kw)
  put(f,'free',free.tocsc())
  if c['axis']==1:put(f,'rows',free)
  assert before==fingerprint() and all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()))
  f['preserved']=[1]*3
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.preprocessing._data as source
 import compare_csr_projections as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(shared.__file__),Path(source.__file__)]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-quantile-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);lines=['1',' '.join(str(c[k]) for k in ['fit','query','nq','subsample','seed','ignore','normal','axis','action'])]
   for x in arrays:lines += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   differences=[];strict=[];rounding=[];max_abs=0.;max_relative=0.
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
     value=actual[field];wanted=np.asarray(wanted).ravel(order='F');groups+=1
     exact=np.array_equal(value,wanted,equal_nan=True)
     signs=exact and np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0]))
     if not exact or not signs:
      strict.append(field)
      compatible=value.shape==wanted.shape and c['normal']==1 and field.endswith('_data')
      if compatible:
       finite=np.isfinite(wanted)&np.isfinite(value);delta=abs(value[finite]-wanted[finite]);rel=delta/np.maximum(abs(wanted[finite]),np.finfo(float).tiny)
       max_abs=max(max_abs,float(delta.max(initial=0)));max_relative=max(max_relative,float(rel.max(initial=0)))
       compatible=np.array_equal(np.isnan(value),np.isnan(wanted)) and np.array_equal(np.isposinf(value),np.isposinf(wanted)) and np.array_equal(np.isneginf(value),np.isneginf(wanted)) and np.all(delta<=2e-10+2e-11*abs(wanted[finite]))
       compatible=compatible and np.array_equal(value==0,wanted==0) and np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0]))
      if compatible:rounding.append(field)
      else:differences.append(field)
   records.append(dict(case=number,config=c,source_error=error,differences=differences,strict_differences=strict,inherited_normal_rounding=rounding,max_abs_error=max_abs,max_relative_error=max_relative,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),strict_difference_cases=[r['case'] for r in records if r['strict_differences']],records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('CSC QuantileTransformer:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
