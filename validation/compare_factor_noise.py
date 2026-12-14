"""Raw FactorAnalysis state with zero/tiny/positive initial noise versus sklearn."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,sklearn,scipy
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();cases=[]
 for seed in [0,42]:
  for n,p in [(12,3),(5,9),(1,4),(19,1),(33,9)]:
   rng=np.random.RandomState(seed+n+p);x=rng.normal(size=(n,p))+.2*np.arange(p);q=rng.normal(size=(3,p))
   if p==1:x+=1.e16;q=x[:3].copy()
   for kind in ['zero','partial_zero','positive','tiny','large']:
    init=np.linspace(.3,1.7,p)
    if kind=='zero':init[:]=0
    if kind=='partial_zero':init[::2]=0
    if kind=='tiny':init*=1.e-20
    if kind=='large':init*=1.e12
    for k in sorted({0,1,min(n,p),p+2}):
     for solver in [0,1]:
      for rotation in [0,1]:
       for limit in [1,2,4]:
        power=3 if (k+limit+seed)%2 else 0
        m=FactorAnalysis(n_components=k,noise_variance_init=init,svd_method='randomized' if solver else 'lapack',rotation='varimax' if rotation else None,max_iter=limit,iterated_power=power,random_state=seed)
        with warnings.catch_warnings(record=True) as notes:
         warnings.simplefilter('always');z=m.fit_transform(x);t=m.transform(q);cov=m.get_covariance()
        expected=[[m.n_iter_,len(m.components_),int(not any(issubclass(v.category,ConvergenceWarning) for v in notes))],m.mean_,m.noise_variance_,m.loglike_,m.components_,z,t,cov]
        label=dict(n=n,p=p,k=k,seed=seed,kind=kind,solver=solver,rotation=rotation,limit=limit,power=power)
        request=f'{n} {p} {k} {solver} {rotation} {limit} {power} {seed}\n'+''.join(' '.join(map(str,v.ravel(order='F')))+'\n' for v in [x,q,init])
        cases.append((request,label,expected))
 fields=['metadata','mean','noise','history','components','train','query','covariance'];groups=0;differences=[];maximum={}
 for first in range(0,len(cases),32):
  chunk=cases[first:first+32];proc=subprocess.run([str(a.executable)],input=''.join(v[0] for v in chunk),text=True,capture_output=True);assert proc.returncode==0,(first,proc.stderr[-2000:]);lines=iter(proc.stdout.splitlines())
  for index,(_,label,expected) in enumerate(chunk,1):
   assert next(lines)==f'CASE {index}'
   for field,want in zip(fields,expected):
    got=np.fromstring(next(lines),sep=' ');want=np.asarray(want).ravel(order='F');groups+=1
    passed=got.shape==want.shape and (np.array_equal(got,want) if field=='metadata' else np.allclose(got,want,rtol=3.e-7,atol=3.e-7,equal_nan=True))
    finite=np.isfinite(got)&np.isfinite(want) if got.shape==want.shape else np.zeros(0,dtype=bool);error=float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0)) if got.shape==want.shape else 0.;maximum[field]=max(maximum.get(field,0),error)
    if not passed:differences.append(dict(case=label,field=field,native_size=got.size,source_size=want.size,max_scaled_finite_error=error,nonfinite_mismatch=not np.array_equal(np.isfinite(got),np.isfinite(want))))
  assert next(lines,None) is None
  if first%320==0:print(first+len(chunk),'noise initializations checked',flush=True)
 report=dict(configurations=len(cases),groups=groups,difference_groups=len(differences),differences=differences,max_scaled_finite_errors=maximum,sklearn=sklearn.__version__,scipy=scipy.__version__,source_sha256=sha(Path(sklearn.__file__).parent/'decomposition/_factor_analysis.py'),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(v[0] for v in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(len(cases),'noise configurations;',groups,'raw groups;',len(differences),'differences')
if __name__=='__main__':main()
