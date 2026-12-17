"""Actual sklearn posterior/uncertainty oracle at arbitrary and null-space queries."""
from pathlib import Path
import hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.linear_model import BayesianRidge
import sklearn.linear_model._bayes as source
from scipy.linalg import _flapack
import build_bayesian_svd as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compare():
 assert sys.version_info[:3]==(3,13,3)
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 report=dict(status='running',records=[],fields=0,max_scaled_error=0.,rtol=3e-8,atol=3e-8,
             source={str(Path(p)):sha(p) for p in [source.__file__,_flapack.__file__]})
 def save():(OUT/'nullspace.json').write_text(json.dumps(report,indent=2)+'\n')
 shapes=[(3,7),(7,11),(8,8),(31,3),(1,3),(13,1),(5,21)]
 configurations=list(itertools.product(range(len(shapes)),range(3),range(2),range(2),range(2),range(2)))
 save()
 for case,(ds,kind,weighted,intercept,history,capped) in enumerate(configurations):
  n,p=shapes[ds];rng=np.random.default_rng(3081+ds)
  x=rng.normal(scale=.4,size=(n,p));y=.3+x@np.linspace(-.6,.7,p)+rng.normal(scale=.03,size=n)
  if kind==1 and p>1:x[:,-1]=2*x[:,0]
  if kind==2:x[:]=0
  w=.2+rng.random(n)
  if n>2:w[::4]=0
  # Include arbitrary extrapolation and coordinate directions outside the row space.
  q=np.r_[rng.normal(size=(7,p)),np.eye(p)]
  m=len(q);mode=weighted+2*((ds+kind+weighted+intercept+history+capped)%2)
  cap=1 if capped else 300;tol=1e-8;alpha=2. if capped else -1.;lam=.3 if capped else -1.
  options=dict(fit_intercept=bool(intercept),compute_score=bool(history),max_iter=cap,tol=tol,
               alpha_init=None if alpha==-1 else alpha,lambda_init=None if lam==-1 else lam)
  model=BayesianRidge(**options)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');model.fit(x,y[:,None] if mode>=2 else y,sample_weight=w if weighted else None)
   training,training_std=model.predict(x,return_std=True);pred,std=model.predict(q,return_std=True)
  data=OUT/'nullspace.in';actual=OUT/'nullspace.out'
  with data.open('w') as f:
   f.write(f'{n} {p} {m} {mode} {intercept} {history} {cap} {tol} {alpha} {lam}\n')
   np.savetxt(f,np.c_[x,y,w],fmt='%.17g');np.savetxt(f,q,fmt='%.17g')
  with (OUT/'nullspace_driver.log').open('w') as log:
   run=subprocess.run([binaries['reference_bayesian_nullspace'],data,actual],stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(case,(OUT/'nullspace_driver.log').read_text())
  expected=[[p,model.n_iter_],model.coef_,[model.intercept_,model.alpha_,model.lambda_],model.sigma_.ravel(order='F'),
            training,training_std,pred,std,np.asarray(model.scores_),model.X_offset_]
  rows=actual.read_text().splitlines();assert len(rows)==len(expected),(case,len(rows))
  try:
   for field,(row,want) in enumerate(zip(rows,expected)):
    got=np.fromstring(row,sep=' ');want=np.asarray(want).ravel()
    assert got.shape==want.shape,(case,field,got.shape,want.shape)
    if field==0:np.testing.assert_array_equal(got,want)
    else:np.testing.assert_allclose(got,want,rtol=report['rtol'],atol=report['atol'],equal_nan=True,err_msg=str((case,field)))
    finite=np.isfinite(got)&np.isfinite(want)
    report['max_scaled_error']=max(report['max_scaled_error'],float(np.max(abs(got[finite]-want[finite])/(1+abs(want[finite])),initial=0)))
    report['fields']+=got.size
  except Exception:
   report.update(status='failed',failed_configuration=[ds,kind,weighted,intercept,history,capped],failed_case=case);save();raise
  report['records'].append(dict(configuration=[ds,kind,weighted,intercept,history,capped],queries=m,n_iter=int(model.n_iter_)))
  if (case+1)%56==0:save();print(f'{case+1} Bayesian posterior/query configurations PASS',flush=True)
 assert all(sha(p)==h for p,h in package['inputs'].items())
 report.update(status='passed',configurations=len(configurations));save()
 print('Bayesian arbitrary/null-space posterior oracle PASS',flush=True)
 return report

if __name__=='__main__':compare()
