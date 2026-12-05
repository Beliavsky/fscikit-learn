"""CSC RobustScaler reference comparisons, with explicit inherited PPF rounding limits."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import RobustScaler,robust_scale
from compare_robust import config,matrix

def fixtures():
 for seed,style,fit,query,scaling,unit,axis in itertools.product([0,42],[0,1,2],[1,2],[0,1],[0,1],[0,1],[0,1]):
  yield config(seed=seed,style=style,fit_kind=fit,query_kind=query,center=0,qcenter=0,scaling=scaling,qscaling=scaling,unit=unit,axis=axis)
 for scenario,style,axis in itertools.product(['zero','missing','allnan','tiny','huge','huge_span'],[1,2],[0,1]):
  yield config(fit_kind=1,query_kind=1,center=0,qcenter=0,scenario=scenario,style=style,axis=axis)
 for low,high,unit,axis in itertools.product([0.,10.,25.,50.],[50.,75.,100.],[0,1],[0,1]):
  yield config(fit_kind=1,query_kind=1,center=0,qcenter=0,low=low,high=high,unit=unit,axis=axis)
 for fit,query in [(0,1),(1,0)]:
  for unit in [0,1]:yield config(fit_kind=fit,query_kind=query,center=0,qcenter=0,unit=unit)
 for tail in [1,2,3,4]:
  for axis in [0,1]:yield config(fit_kind=1,query_kind=1,center=0,qcenter=0,tail=tail,axis=axis)
 for scenario in ['too_many','fit_inf','query_inf','empty','bad_axis','bad_quantile','center','unfitted','missing_scale','width','inverse_width']:
  yield config(fit_kind=1,query_kind=1,center=0,qcenter=0,scenario=scenario)

def inputs(c):
 arrays=[matrix(c['p'],n,c['style'],c['seed']+i).T for i,n in enumerate([c['n'],c['m']])]
 if c['seed']==0:arrays=[sp.csc_array(a) for a in arrays]
 for a in arrays:
  if c['scenario'] in ['zero','allnan','tiny','huge']:a.data.fill(dict(zero=0.,allnan=np.nan,tiny=1e-310,huge=1e308)[c['scenario']])
  if c['scenario']=='huge_span':a.data[::2]=-1e308;a.data[1::2]=1e308
  if c['scenario']=='missing':a.data[::3]=np.nan
 tail=c.get('tail',0)
 if tail:
  a=arrays[1] if tail==4 else arrays[0];a.indices=np.r_[a.indices,0];a.data=np.r_[a.data,np.inf if tail in [3,4] else np.nan if tail==2 else 99.]
 if c['scenario']=='too_many':arrays[0]=sp.csc_array(([1.,2.,3.],[0,0,0],[0,3]),shape=(2,1));arrays[1]=sp.csc_array([[1.]])
 if c['scenario']=='fit_inf':arrays[0].data[0]=np.inf
 if c['scenario']=='query_inf':arrays[1].data[0]=np.inf
 if c['scenario']=='empty':arrays[0]=sp.csc_array((0,c['p']))
 if c['scenario']=='width':arrays[1]=arrays[1][:,:-1]
 if c['scenario']=='inverse_width':arrays[1]=arrays[1][:,:-1];c['action']=1;c['qscaling']=0
 if c['scenario']=='bad_axis':c['axis']=2
 if c['scenario']=='bad_quantile':c['low']=80.;c['high']=20.
 if c['scenario']=='center':c['center']=1
 if c['scenario']=='unfitted':c['mode']=1
 if c['scenario']=='missing_scale':c['scaling']=0;c['qscaling']=1
 return arrays

def put(fields,prefix,a):
 sparse=sp.issparse(a);fields.update({prefix+'_shape':a.shape,prefix+'_ptr':a.indptr.copy()+1 if sparse else [],prefix+'_idx':a.indices.copy()+1 if sparse else [],prefix+'_data':a.data.copy() if sparse else a.copy()})

def oracle(c,arrays):
 x,q=[a if kind else a.toarray() for a,kind in zip(arrays,[c['fit_kind'],c['query_kind']])]
 fingerprints=lambda:[(a.indptr.tobytes(),a.indices.tobytes(),a.data.tobytes()) for a in arrays]
 original=fingerprints();state=np.random.get_state();f={}
 m=RobustScaler(with_centering=bool(c['center']),with_scaling=bool(c['scaling']),quantile_range=(c['low'],c['high']),unit_variance=bool(c['unit']))
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  if c['mode']==1:m.transform(q)
  if c['fit_kind']==2:m.fit_transform(x)
  else:m.fit(x)
  f.update(center=[] if m.center_ is None else m.center_.copy(),scale=[] if m.scale_ is None else m.scale_.copy(),metadata=[m.n_features_in_,int(m.center_ is not None),int(m.scale_ is not None)])
  put(f,'train',m.transform(x));m.with_centering=bool(c['qcenter']);m.with_scaling=bool(c['qscaling'])
  if c['action']!=1:put(f,'query',m.transform(q))
  put(f,'inverse',m.inverse_transform(q));put(f,'free',robust_scale(x,with_centering=bool(c['center']),with_scaling=bool(c['scaling']),quantile_range=(c['low'],c['high']),unit_variance=bool(c['unit']),axis=c['axis']))
  f['vector']=robust_scale(x.ravel(order='F'),with_centering=bool(c['center']),with_scaling=bool(c['scaling']),quantile_range=(c['low'],c['high']),unit_variance=bool(c['unit']),axis=c['axis']) if not sp.issparse(x) else []
  assert original==fingerprints() and all(np.array_equal(a,b) for a,b in zip(state,np.random.get_state()))
  f['preserved']=[1]*3;m.with_centering=bool(c['center']);m.with_scaling=bool(c['scaling']);m.fit(arrays[1].toarray())
  f.update(refit_center=[] if m.center_ is None else m.center_.copy(),refit_scale=[] if m.scale_ is None else m.scale_.copy(),refit=[m.n_features_in_,int(m.center_ is not None),int(m.scale_ is not None)])
 return f

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.preprocessing._data as source
 import compare_robust as shared
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(p.resolve()):sha(p) for p in [a.executable,Path(__file__),Path(shared.__file__),Path(source.__file__)]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-csc-robust-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   arrays=inputs(c);rows=['1',' '.join(str(c[k]) for k in ['fit_kind','query_kind','center','scaling','unit','axis','mode','action','qcenter','qscaling','low','high'])]
   for x in arrays:rows += [f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(rows)+'\n');error=None;expected=None
   try:expected=oracle(c,arrays)
   except (ValueError,TypeError,AttributeError,AssertionError) as e:error=str(e)
   p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   differences=[];strict=[];rounding=[];max_relative=0.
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
      # Existing inverse-normal implementation differs from SciPy ndtri by a few ULP.
      compatible=value.shape==wanted.shape and c['unit'] and (field in ['scale','refit_scale'] or field.endswith('_data') or field=='vector')
      if compatible:
       finite=np.isfinite(wanted)&np.isfinite(value)
       relative=np.abs(value[finite]-wanted[finite])/np.maximum(np.abs(wanted[finite]),np.finfo(float).tiny)
       max_relative=max(max_relative,float(relative.max(initial=0)))
       compatible=np.array_equal(np.isnan(value),np.isnan(wanted)) and np.array_equal(np.isposinf(value),np.isposinf(wanted)) and np.array_equal(np.isneginf(value),np.isneginf(wanted)) and np.all(relative<=8*np.finfo(float).eps)
       compatible=compatible and np.array_equal(value==0,wanted==0) and np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0]))
      if compatible:rounding.append(field)
      else:differences.append(field)
   records.append(dict(case=number,config=c,source_error=error,differences=differences,strict_differences=strict,inherited_ppf_rounding=rounding,max_relative_error=max_relative,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen}
 failures=[r['case'] for r in records if r['differences']]
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(dict(configurations=len(records),comparison_groups=groups,failures=failures,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),strict_difference_cases=[r['case'] for r in records if r['strict_differences']],records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 print('CSC RobustScaler:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
