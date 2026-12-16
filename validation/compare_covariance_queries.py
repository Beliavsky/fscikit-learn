"""Actual sklearn query behavior for six covariance classes and numerical edges."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn,scipy
from sklearn.covariance import EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV
import sklearn.covariance._empirical_covariance as source
import scipy.spatial.distance as distance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 frozen={str(p):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__),Path(distance.__file__),Path(distance._distance_wrap.__file__)]}
 lines=[];cases=[]
 for seed in [0,42,2026]:
  rng=np.random.RandomState(seed)
  for p in [1,2,3,4,7,8,17,33]:
   for pattern in ['positive','singular','negative','zero','diagonal','overflow','offset','asymmetric','nonfinite']:
    b=rng.normal(size=(p,p));cov=b@b.T+np.eye(p);precision=cov.copy();loc=rng.normal(size=p);q=rng.normal(size=(7,p))
    if pattern=='singular':cov[-1,:]=0;cov[:,-1]=0;precision=cov.copy()
    if pattern=='negative':precision=-np.eye(p)
    if pattern=='zero':cov[:]=0;precision[:]=0
    if pattern=='diagonal':cov=np.diag(np.geomspace(1e-3,1e3,p));precision=np.diag(1/np.diag(cov))
    if pattern=='overflow':cov=np.eye(p);precision=np.eye(p);q*=1e200
    if pattern=='offset':loc*=1e12;q+=loc
    if pattern=='asymmetric':precision=rng.normal(size=(p,p))
    if pattern=='nonfinite':precision[0,0]=np.nan if seed==0 else np.inf
    q[0]=loc
    for stored in [False,True]:
     for kind,cls in enumerate([EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV],1):
      m=cls();m.store_precision=stored;m.n_features_in_=p;m.location_=loc.copy();m.covariance_=cov.copy();m.precision_=precision.copy()
      with warnings.catch_warnings():
       warnings.simplefilter('ignore');want_precision=m.get_precision();want=m.mahalanobis(q)
      label=dict(seed=seed,p=p,pattern=pattern,stored=stored,kind=kind)
      cases.append((label,q.copy(),loc.copy(),want_precision,want))
      lines.append(f'{kind} {p} {len(q)} {int(stored)}')
      lines.append(' '.join(format(v,'.17g') for v in loc))
      lines.extend(' '.join(format(v,'.17g') for v in row) for row in np.vstack([cov,precision,q]))
 text='\n'.join(lines)+'\n';run=subprocess.run([str(a.executable)],input=text,capture_output=True,text=True)
 assert run.returncode==0,(run.stdout[-1000:],run.stderr[-2000:])
 rows=iter(run.stdout.splitlines());failures=[];maxerr=0.;replay_count=0;values=0
 for label,q,loc,want_precision,want in cases:
  p=label['p'];got=np.fromstring(next(rows),sep=' ');actual_precision=np.array([np.fromstring(next(rows),sep=' ') for _ in range(p)])
  replay=EmpiricalCovariance();replay.n_features_in_=p;replay.location_=loc;replay.precision_=actual_precision;replay.covariance_=np.eye(p)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');replayed=replay.mahalanobis(q)
  # Exact same-parameter Source replay isolates query arithmetic from pinvh roundoff.
  exact=np.array_equal(got,replayed,equal_nan=True) and np.array_equal(np.signbit(got[got==0]),np.signbit(replayed[replayed==0]))
  close=np.allclose(got,want,rtol=3e-9,atol=3e-10,equal_nan=True) and np.allclose(actual_precision,want_precision,rtol=3e-9,atol=3e-10,equal_nan=True)
  if not exact or not close:failures.append(dict(config=label,exact_replay=exact,source_close=close,actual=got.tolist(),expected=want.tolist(),replay=replayed.tolist()))
  replay_count+=int(exact);values+=len(got)+actual_precision.size
  finite=np.isfinite(got)&np.isfinite(want)
  maxerr=max(maxerr,float(np.max(abs(got[finite]-want[finite]),initial=0)))
 assert next(rows,None) is None
 assert all(sha(p)==h for p,h in frozen.items())
 report=dict(status='failed' if failures else 'passed',cases=len(cases),values=values,exact_same_parameter_replays=replay_count,failures=failures,max_absolute_distance_error=maxerr,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=hashlib.sha256(text.encode()).hexdigest(),output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','failures']},flush=True);assert not failures,failures[:2]
if __name__=='__main__':main()
