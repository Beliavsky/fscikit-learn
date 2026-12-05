"""Source estimator checks for weighted/warm independent coordinate fits."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import ElasticNetCV,LassoCV
import compare_csr_projections as shared

def config(**kw):
 c=dict(kind=0,storage=0,rank=0,positive=0,intercept=1,selection=0,weightmode=0,grid=0,cv=3,maxiter=500,seed=17,precompute=0,tol=1e-9,eps=.01,scalar=-2.,scenario='normal');c.update(kw);return c

def split_indices(c):
 from sklearn.model_selection import GroupKFold,TimeSeriesSplit
 scenario=c['scenario']
 if scenario=='group':return list(GroupKFold(3).split(np.zeros((18,1)),groups=np.arange(18)%6))
 if scenario=='time':return list(TimeSeriesSplit(n_splits=3,test_size=3,gap=1).split(np.zeros((18,1))))
 if scenario=='single':return [(np.array([12,4,2,9,1,7,0,6]),np.array([17,15,14,16]))]
 if scenario=='unequal':return [(np.arange(10),np.array([17])),(np.arange(4,18),np.arange(4)),(np.arange(15),np.arange(8,18))]
 if scenario=='repeated':return [(np.array([0,0,3,7,4,4,10,8,13]),np.array([16,14,16,17])),(np.array([17,16,12,11,10,8,7,7,2]),np.array([0,3,5]))]
 if scenario=='overlap':return [(np.arange(12),np.arange(6,18)),(np.arange(8,18),np.arange(10))]
 if scenario=='bad_train':return [(np.array([0,18]),np.array([1,3]))]
 if scenario=='bad_test':return [(np.arange(12),np.array([18]))]
 if scenario=='empty_train':return [(np.array([],dtype=int),np.array([1,3]))]
 raise AssertionError(scenario)

def fixtures():
 for kind,storage,scenario,weightmode,grid in itertools.product(range(2),range(3),['single','unequal','repeated','overlap','group','time'],range(2),range(2)):
  yield config(kind=kind,storage=storage,scenario=scenario,weightmode=weightmode,grid=grid,rank=grid,selection=grid,positive=grid,precompute=1)
 for kind,storage,scenario in itertools.product(range(2),range(3),['bad_train','bad_test','empty_train']):
  yield config(kind=kind,storage=storage,scenario=scenario,precompute=1)


def inputs(c):
 x=shared.sparse(18,5,2 if c['positive'] else 0,17);x=x if c['storage']==1 else x.tocsc();dense=x.toarray();rng=np.random.RandomState(71)
 y=(2+.7*dense[:,0]-.3*dense[:,1]+rng.normal(size=18)*.02)[:,None]
 w=1+(np.arange(18)%3).astype(float);w[:2]=0
 if c['scenario']=='constant':y[:]=3
 if c['scenario']=='target':y=y[:-1]
 if c['scenario']=='nan':x.data[0]=np.nan
 if c['scenario']=='ynan':y[0,0]=np.nan
 if c['scenario']=='weights':w=w[:-1]
 if c['scenario']=='zero_weights':w[:]=0
 if c['scenario']=='fold_zero':w[:6]=0
 ratios=np.array([.3,.8]);alphas=np.array([.2,.01,.05])
 if c['scenario']=='ratio':ratios=np.array([0.])
 if c['scenario']=='alphas':alphas[0]=-1
 return x,y,w,ratios,alphas

def controls(c):
 r=c.copy()
 if c['scenario']=='cv':r['cv']=19
 if c['scenario']=='iterations':r['maxiter']=0
 if c['scenario']=='eps':r['eps']=0
 return r

def oracle(c,x,target,weights,ratios,alphas):
 r=controls(c);kw=dict(cv=split_indices(c),max_iter=r['maxiter'],tol=r['tol'],eps=r['eps'],n_alphas=5,fit_intercept=bool(c['intercept']),positive=bool(c['positive']),selection='random' if c['selection'] else 'cyclic',random_state=r['seed'],precompute=['auto',False,True][c['precompute']],alphas=None if c['grid'] else alphas)
 m=LassoCV(**kw) if c['kind'] else ElasticNetCV(l1_ratio=ratios,**kw)
 design=np.asfortranarray(x.toarray()) if c['storage']==0 else x
 y=target[:,0] if c['rank']==0 else np.asfortranarray(target)
 weight_kw={} if c['weightmode']==0 else dict(sample_weight=weights if c['weightmode']==1 else c['scalar'])
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');m.fit(design,y,**weight_kw)
 nr=1 if c['kind'] else len(ratios);a=np.asarray(m.alphas_)
 if a.ndim==1:a=np.tile(a,(nr,1))
 mse=np.asarray(m.mse_path_).reshape(nr,len(a[0]),len(split_indices(c)));mean=mse.mean(axis=2);selected_ratio=0 if c['kind'] else int(np.flatnonzero(ratios==m.l1_ratio_)[0]);best=float(mean[selected_ratio,np.argmin(mean[selected_ratio])])
 result=dict(coefficients=m.coef_.ravel(),intercept=[m.intercept_],dual_gap=[m.dual_gap_],iterations=[m.n_iter_],choice=[m.alpha_,1. if c['kind'] else m.l1_ratio_,best],alphas=a.ravel(),mse=mse.transpose(0,2,1).ravel(),prediction=m.predict(design).ravel(),metadata=[x.shape[1],1,0],input_shape=x.shape,input_ptr=x.indptr+1,input_idx=x.indices+1,input_data=x.data.copy(),target=target.ravel(order='F'),weights=weights,preserved=[1])
 for i,(train,test) in enumerate(split_indices(c),1):result['train'+str(i)]=train+1;result['test'+str(i)]=test+1
 return result


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 import sklearn.linear_model._coordinate_descent as source
 import sklearn.linear_model._base as base
 import sklearn.linear_model._cd_fast as kernel
 import sklearn.utils.sparsefuncs as sparsefuncs
 import sklearn.model_selection._split as split_source
 import numpy._core._multiarray_umath as numpy_kernel
 modules=[source,base,kernel,sparsefuncs,split_source,numpy_kernel,sp._csr,sp._csc,sp._sparsetools,shared]
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [Path(__file__),a.executable,*[m.__file__ for m in modules]]};records=[];groups=0
 with tempfile.TemporaryDirectory(prefix='fsklearn-coordinate-cv-splits-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for number,c in enumerate(fixtures()):
   x,y,w,ratios,alphas=inputs(c);state=np.random.get_state();saved=(x.indptr.copy(),x.indices.copy(),x.data.copy());error=None;error_type=None
   try:expected=oracle(c,x,y,w,ratios,alphas)
   except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError,UnboundLocalError) as e:error=str(e);error_type=type(e).__name__
   assert all(np.array_equal(v,z) for v,z in zip(state,np.random.get_state()))
   assert all(np.array_equal(v,z,equal_nan=True) for v,z in zip(saved,(x.indptr,x.indices,x.data)))
   r=controls(c);lines=[' '.join(str(r[k]) for k in ['kind','storage','rank','positive','intercept','selection','weightmode','grid','cv','maxiter','seed','precompute','tol','eps','scalar']),str(len(ratios)),' '.join(map(str,ratios)),str(len(alphas)),' '.join(map(str,alphas)),f'{y.shape[0]} {y.shape[1]}',' '.join(format(v,'.17g') for v in y.ravel(order='F')),str(len(w)),' '.join(format(v,'.17g') for v in w),f'{x.shape[0]} {x.shape[1]} {len(x.data)} {len(x.indptr)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
   folds=split_indices(c);lines.append(str(len(folds)))
   for train,test in folds:lines.extend([str(len(train)),' '.join(map(str,train+1)),str(len(test)),' '.join(map(str,test+1))])
   inp.write_text('\n'.join(lines)+'\n');p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];numeric={};iteration_difference=None;gram_zero_alpha_limit=False
   if (error is not None)!=bool(p.returncode):differences.append('rejection')
   if error is not None and p.returncode and ('fscikit-learn:' not in p.stdout or 'SIGFPE' in p.stderr):differences.append('guard diagnostic')
   if error is None and not p.returncode:
    lines=iter(out.read_text().splitlines());actual={}
    for line in lines:
     key,count=line.split();actual[key]=np.fromstring(next(lines),sep=' ');assert len(actual[key])==int(count)
    assert actual.keys()==expected.keys()
    for field,wanted in expected.items():
     groups+=1;wanted=np.asarray(wanted).ravel();value=actual[field]
     if field in ['coefficients','intercept','dual_gap','prediction','alphas','mse','choice']:
      if not np.array_equal(value,wanted,equal_nan=True):
       finite=np.isfinite(value)&np.isfinite(wanted);numeric[field]=float(np.max(abs(value[finite]-wanted[finite])/(1+abs(wanted[finite])))) if finite.any() else 0.
      if not np.allclose(value,wanted,rtol=3e-8,atol=3e-9,equal_nan=True):differences.append(field)
     elif not np.array_equal(value,wanted,equal_nan=True):differences.append(field)
   if error is None and not p.returncode and 'iterations' in differences:
    iteration_difference=dict(native=actual['iterations'].tolist(),source=np.asarray(expected['iterations']).tolist())
    if differences==['iterations'] and c['storage']==0 and c['precompute']==2 and actual['choice'][0]==0 and expected['choice'][0]==0:
     # Alpha=0 Gram convergence can depend on exact cancellation of the dual
     # gradient, which varies with backend reduction rounding. Retain strict
     # failures and independently verify the fitted least-squares solution.
     design=x.toarray();weight=w if c['weightmode']==1 else np.ones(x.shape[0]);mass=weight.sum()
     xm=np.average(design,axis=0,weights=weight) if c['intercept'] else np.zeros(x.shape[1])
     ym=np.average(y[:,0],weights=weight) if c['intercept'] else 0.
     solution=np.linalg.lstsq((design-xm)*np.sqrt(weight[:,None]),(y[:,0]-ym)*np.sqrt(weight),rcond=None)[0]
     assert np.allclose(actual['coefficients'],solution,rtol=3e-8,atol=3e-9)
     assert np.isfinite(actual['dual_gap']).all() and np.max(np.abs(actual['dual_gap']))<3e-9
     assert np.all((actual['iterations']>0)&(actual['iterations']<=c['maxiter']))
     gram_zero_alpha_limit=True
   records.append(dict(case=number,config=c,source_error=error,source_error_type=error_type,differences=differences,numeric_differences=numeric,iteration_difference=iteration_difference,gram_zero_alpha_limit=gram_zero_alpha_limit,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']];unexpected=[r['case'] for r in records if r['differences'] and not r['gram_zero_alpha_limit']]
 data=dict(source_numerical_oracle_complete=not any(r['source_error_type']=='UnboundLocalError' for r in records),source_internal_failure_cases=[r['case'] for r in records if r['source_error_type']=='UnboundLocalError'],configurations=len(records),comparison_groups=groups,paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),failures=failures,unexpected_failures=unexpected,source_strict_parity=not failures,gram_zero_alpha_iteration_cases=[r['case'] for r in records if r['gram_zero_alpha_limit']],records=records,inputs_sha256=frozen,solver_tolerance=dict(rtol=3e-8,atol=3e-9),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(data,indent=2)+'\n');print('Coordinate CV splits:',len(records),'cases; strict differences:',failures,'unexpected failures:',unexpected,flush=True);raise SystemExit(bool(unexpected))
if __name__=='__main__':main()
