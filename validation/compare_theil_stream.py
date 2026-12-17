"""Compare actual sklearn TheilSen sampled/exhaustive fits and RNG progression."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,sys,warnings
from unittest.mock import patch
import numpy as np
import scipy,sklearn
from scipy.special import binom
from scipy.linalg import _flapack
from sklearn.linear_model import TheilSenRegressor
import sklearn.linear_model._theil_sen as source
from sklearn.exceptions import ConvergenceWarning


def main():
 p=argparse.ArgumentParser();p.add_argument('--executable',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6' and scipy.__version__=='1.15.3'
 a.report.parent.mkdir(parents=True,exist_ok=True);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out')
 records=[];rejections=[];fields=indices_count=state_values=gaussian_values=0;maximum=0.
 configurations=[]
 for n,p in [(1,1),(2,1),(7,1),(12,2),(21,3),(40,4),(3,5)]:
  for intercept,seed,mode,variant,capped in itertools.product([False,True],[0,7,42,2026,2147483648,4294967295],[0,1],range(3),[False,True]):
   if variant==2 and p==1:continue
   if seed>2147483647 and mode==0:continue
   configurations.append((n,p,intercept,seed,mode,variant,capped))
 for case,(n,p,intercept,seed,mode,variant,capped) in enumerate(configurations):
  data_rng=np.random.RandomState((1000+seed+n+p)%2**32);x=data_rng.normal(size=(n,p));q=data_rng.normal(size=(7,p))
  if variant==2:x[:,-1]=x[:,0];q[:,-1]=q[:,0]
  y=x@np.linspace(.3,1.4,p)+.7+data_rng.normal(scale=.1,size=n)
  if n>4:y[:2]+=[7.,-6.]
  subsamples=0 if variant!=1 else (min(n,p+2) if n>=p else n)
  cap=[17,5,11][variant];maxiter=1 if capped else 300;tol=1e-14 if capped else 1e-6
  with inp.open('w') as stream:
   stream.write(f'{n} {p} {subsamples} {cap} {int(intercept)} {maxiter} {tol:.17g} {seed} {mode}\n')
   np.savetxt(stream,np.column_stack([x,y]),fmt='%.17g');np.savetxt(stream,q,fmt='%.17g')
  run=subprocess.run([str(a.executable.resolve()),str(inp.resolve()),str(out.resolve())],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
  if run.returncode:
   state=np.random.RandomState(seed);state.normal();state.uniform(size=3);failure=None
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for rejected_stage in range(1,4):
     m=(subsamples or None) if rejected_stage!=2 else n;population=cap if rejected_stage!=2 else 1
     try:TheilSenRegressor(fit_intercept=intercept,n_subsamples=m,max_subpopulation=population,max_iter=maxiter,tol=tol,random_state=state if mode else seed,n_jobs=1).fit(x,y)
     except ValueError as exc:failure=(type(exc).__name__,str(exc));break
   assert failure and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout and 'Fortran runtime error' not in run.stdout,(case,configurations[case],failure,run.stdout)
   rejections.append(dict(case=case,configuration=configurations[case],stage=rejected_stage,source_error=failure,native_output=run.stdout))
   continue
  rows=iter(out.read_text().splitlines());state=np.random.RandomState(seed);state.normal();state.uniform(size=3)
  for stage in range(1,4):
   m=(subsamples or None) if stage!=2 else n;population=cap if stage!=2 else 1
   actual_rng=state if mode else seed;seen=[];original=source._lstsq
   def capture(X,y,indices,fit_intercept):
    seen.append(np.array(indices,copy=True));return original(X,y,indices,fit_intercept)
   with warnings.catch_warnings(record=True) as caught,patch.object(source,'_lstsq',capture):
    warnings.simplefilter('always');model=TheilSenRegressor(fit_intercept=intercept,n_subsamples=m,max_subpopulation=population,max_iter=maxiter,tol=tol,random_state=actual_rng,n_jobs=1).fit(x,y)
   selected=np.vstack(seen)+1;resolved=selected.shape[1];exhaustive=np.rint(binom(n,resolved))<=population
   converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
   metadata=np.array([model.n_subpopulation_,resolved,model.n_iter_,model.n_features_in_,1,int(exhaustive),int(converged)])
   expected=[metadata,np.r_[model.intercept_,model.breakdown_,model.coef_],model.predict(x),model.predict(q)]
   with warnings.catch_warnings():warnings.simplefilter('ignore');expected.append(np.array([model.score(x,y)]))
   expected.append(selected.ravel(order='F'));probe=np.random.RandomState();probe.set_state(state.get_state())
   expected.append(probe.randint(0,2**32,size=16,dtype=np.uint32).astype(float));expected.append(probe.normal(size=2))
   error=0.
   for field,want in enumerate(expected):
    actual=np.fromstring(next(rows),sep=' ');want=np.asarray(want,dtype=float).ravel();label=(case,configurations[case],stage,field)
    assert actual.shape==want.shape,(label,actual.shape,want.shape)
    if field in [0,5,6]:np.testing.assert_array_equal(actual,want,err_msg=str(label))
    elif field==7:np.testing.assert_allclose(actual,want,rtol=1e-14,atol=1e-14,err_msg=str(label))
    else:np.testing.assert_allclose(actual,want,rtol=2e-7,atol=2e-7,equal_nan=True,err_msg=str(label))
    finite=np.isfinite(actual)&np.isfinite(want)
    if np.any(finite):error=max(error,float(np.max(abs(actual[finite]-want[finite]))))
    fields+=len(actual)
   maximum=max(maximum,error);indices_count+=selected.size;state_values+=16;gaussian_values+=2
   records.append(dict(case=case,n=n,p=p,intercept=intercept,seed=seed,shared_stream=mode,variant=variant,capped=capped,stage=stage,metadata=metadata.tolist(),subsets=selected.tolist(),max_abs_error=error))
  assert next(rows,None) is None
  if (case+1)%64==0:print(case+1,'configurations passed',flush=True)
 paths={inspect.getsourcefile(TheilSenRegressor),source.__file__,np.random.mtrand.__file__,_flapack.__file__}
 report=dict(status='passed',python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,source_sha256={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sorted(paths)},configurations=len(configurations),successful_configurations=len(configurations)-len(rejections),expected_rejections=rejections,fits=len(records),fields=fields,exact_subset_indices=indices_count,exact_rng_observations=state_values,gaussian_cache_observations=gaussian_values,gaussian_rtol=1e-14,gaussian_atol=1e-14,max_abs_error=maximum,rtol=2e-7,atol=2e-7,source_oracle='actual TheilSenRegressor with captured Source _lstsq input indices; native indices never feed the oracle',records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(len(records),'TheilSen fits passed with exact sampling and RNG state observations',flush=True)
if __name__=='__main__':main()
