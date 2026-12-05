"""Pinned sklearn SelectFromModel sparse prefit/projection comparisons."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection._from_model import _calculate_threshold
import compare_csr_projections as shared

def fixtures():
 for storage,mode,cap,kind,style in itertools.product(range(2),range(3),[-1,0,2,-2],range(3),range(3)):
  yield dict(storage=storage,mode=mode,cap=cap,kind=kind,style=style,scenario='normal',threshold=3.)
 for storage,scenario,mode in itertools.product(range(2),['nan','inf','empty','width','tailfinite','tailnan','tailinf','badcap','unfitted'],[0,1,2]):
  yield dict(storage=storage,mode=mode,cap=-1,kind=0,style=1,scenario=scenario,threshold=0.)

def inputs(c):
 x=shared.sparse(5,6,c['style'],17);x=x if c['storage']==0 else x.tocsc()
 coef=np.array([4.,0.,-4.,2.,0.,-2.])
 if c['scenario']=='nan':x.data[0]=np.nan
 if c['scenario']=='inf':x.data[0]=np.inf
 if c['scenario']=='empty':x=x[:0,:]
 if c['scenario']=='width':coef=coef[:-1]
 if c['scenario'].startswith('tail'):
  x.data=np.r_[x.data,dict(tailfinite=99.,tailnan=np.nan,tailinf=np.inf)[c['scenario']]];x.indices=np.r_[x.indices,0]
 return x,coef

def emit_sparse(result,prefix,x):
 result.update({prefix+'_shape':np.array(x.shape),prefix+'_ptr':x.indptr+1,prefix+'_idx':x.indices+1,prefix+'_data':x.data.copy()})

def oracle(c,x,coef):
 base=LinearRegression();base.coef_=coef.copy();base.intercept_=0.;base.n_features_in_=len(coef)
 if c['scenario']=='unfitted':del base.coef_;del base.intercept_;del base.n_features_in_
 cap=c['cap'] if c['cap']>=0 else None
 if c['cap']==-2:cap=lambda a:a.shape[1]//2
 if c['scenario']=='badcap':cap=7
 threshold=['mean','median',c['threshold']][c['kind']]
 m=SelectFromModel(base,prefit=True,max_features=cap,threshold=threshold)
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  query=x
  if c['storage']==0 and c['scenario']=='tailfinite':
   # SciPy 1.15.3 minor fancy indexing scans len(indices) after allocating
   # pointer-defined nnz. Avoid the unsafe raw-capacity kernel.
   query=sp.csr_matrix((x.data[:x.nnz].copy(),x.indices[:x.nnz].copy(),x.indptr.copy()),shape=x.shape)
  if c['mode'] in [1,2]:m.fit(x)
  z=m.transform(query)
  mask=m.get_support();result=dict(mask=mask.astype(int),indices=m.get_support(indices=True)+1,threshold=[m.threshold_ if c['mode'] else _calculate_threshold(base,abs(coef),threshold)],scores=abs(coef),names=(np.arange(1,len(coef)+1)[mask] if c['mode'] else []),preserved=[1])
  if sp.issparse(z):selected=z
  else:selected=sp.csr_matrix(z) # Native owned CSR adapter for zero selected columns.
  emit_sparse(result,'selected',selected)
  if mask.any():
   back=m.inverse_transform(selected if c['storage']==0 else selected.tocsc());emit_sparse(result,'inverse',back)
  else:
   for field in ['shape','ptr','idx','data']:result['inverse_'+field]=[]
 emit_sparse(result,'input',x)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.feature_selection._from_model as source
 import sklearn.feature_selection._base as selector
 import sklearn.utils.validation as validation
 modules=[source,selector,validation,sp._csr,sp._csc,sp._compressed,sp._sparsetools,shared]
 capacity=Path(__file__).resolve().parent/'results/csc_polynomial/upstream/csr.h'
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(Path(p).resolve()):sha(p) for p in [Path(__file__),a.executable,capacity,*[m.__file__ for m in modules]]}
 records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-sparse-model-selection-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,coef=inputs(c);state=np.random.get_state();error=None
   original=(x.indptr.copy(),x.indices.copy(),x.data.copy())
   try:expected=oracle(c,x,coef)
   except (ValueError,TypeError,AttributeError,IndexError) as e:error=str(e)
   assert all(np.array_equal(v,w) for v,w in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,w,equal_nan=True) for v,w in zip(original,(x.indptr,x.indices,x.data)))
   cap=7 if c['scenario']=='badcap' else c['cap']
   nativecoef=coef if c['scenario']!='unfitted' else []
   lines=[f"{c['storage']} {c['mode']} {cap} {c['kind']} {c['threshold']}",str(len(nativecoef)),' '.join(map(str,nativecoef)),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   inp.write_text('\n'.join(lines)+'\n');p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   differences=[]
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    lines=iter(out.read_text().splitlines());actual={}
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys(),(actual.keys(),expected.keys())
    for field,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[field]
     if not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
     elif not np.array_equal(np.signbit(value[wanted==0]),np.signbit(wanted[wanted==0])):differences.append(field+' zero signs')
   records.append(dict(case=number,config=c,source_error=error,differences=differences,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 data=dict(configurations=len(records),source_active_prefix_adapter_cases=sum(c['storage']==0 and c['scenario']=='tailfinite' for c in fixtures()),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n')
 print('Sparse model selection:',len(records),'cases; failures:',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
