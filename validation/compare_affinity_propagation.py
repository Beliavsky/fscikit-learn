"""Seeded affinity propagation with scalar/vector preferences and functional API."""
import argparse,hashlib,json,subprocess,warnings,os
os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
from pathlib import Path
import numpy as np,sklearn
from sklearn.cluster import AffinityPropagation,affinity_propagation
from sklearn.exceptions import ConvergenceWarning
import sklearn.cluster._affinity_propagation as source

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
 a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 paths=[a.exe,Path(__file__),Path(source.__file__)]
 frozen={str(p.resolve()):sha(p) for p in paths};lines=[];cases=[];warning_count=0
 def case(mode,x,preference=None,damping=.5,limit=200,window=15,seed=0,label=None):
  nonlocal warning_count
  query=x[:min(3,len(x))].copy();kind=0 if preference is None else 1 if np.ndim(preference)==0 else 2
  prefs=np.atleast_1d(preference) if kind else np.empty(0)
  controls=dict(preference=preference,damping=damping,max_iter=limit,convergence_iter=window,random_state=seed)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if mode==2:expected=affinity_propagation(x.copy(),return_n_iter=True,**controls)
   else:
    model=AffinityPropagation(affinity='euclidean' if mode==0 else 'precomputed',**controls).fit(x.copy())
    prediction=model.predict(query) if mode==0 else None
    expected=(model, prediction)
  warning_count+=len(caught)
  convergence=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
  cases.append(((mode,len(x),x.shape[1],kind,damping,limit,window,seed,label),expected,convergence))
  lines.append(f'{mode} {len(x)} {x.shape[1]} {len(query)} {kind} {len(prefs)} {damping} {limit} {window} {seed}')
  lines.extend(' '.join(map(str,row)) for row in np.vstack([x,query]))
  if kind:lines.append(' '.join(map(str,prefs)))
 for seed in [0,7,42,2026]:
  rng=np.random.default_rng(seed)
  for n,p in [(1,2),(2,2),(7,3),(19,4),(40,2)]:
   x=rng.normal(size=(n,p));x[n//2:]+=3
   s=-np.sum((x[:,None]-x[None,:])**2,axis=2)
   for pref in [None,-1.,-20.,np.linspace(-30,-1,n),np.array([-5.])]:
    for mode,data in [(0,x),(1,s),(2,s)]:case(mode,data,pref,seed=seed,label='normal')
  for n in [2,5,13]:
   for kind in ['zeros','equal','ties','asymmetric']:
    s=np.zeros((n,n)) if kind=='zeros' else -np.ones((n,n));np.fill_diagonal(s,0)
    if kind=='ties':s[::2,::2]=-2
    if kind=='asymmetric':s+=rng.normal(0,.1,(n,n))
    for pref in [None,-2.,1.,np.linspace(-3,1,n)]:
     for mode in [1,2]:case(mode,s,pref,seed=seed,label=kind)
  case(2,-np.ones((5,5)),np.finfo(float).max,seed=seed,label='explicit_huge')
  x=rng.normal(size=(17,3));s=-np.sum((x[:,None]-x[None,:])**2,axis=2)
  for damping in [.5,.8,.95]:
   for limit,window in [(1,15),(5,2),(31,5),(200,15)]:
    for mode in [0,1,2]:case(mode,x if mode==0 else s,np.linspace(-20,0,17),damping,limit,window,seed,'limits')
 payload='\n'.join(lines)+'\n'
 proc=subprocess.run([str(a.exe.resolve())],input=payload,capture_output=True,text=True,timeout=240)
 assert proc.returncode==0,(proc.stdout[-3000:],proc.stderr)
 rows=iter(proc.stdout.splitlines());values=0;maximum=0.;by_mode={}
 def vector():return np.fromstring(next(rows),sep=' ')
 def compare(got,want,label,exact=False):
  nonlocal values,maximum
  got=np.asarray(got);want=np.asarray(want);assert got.shape==want.shape,(label,got.shape,want.shape)
  assert np.allclose(got,want,rtol=0 if exact else 5e-13,atol=0 if exact else 5e-13,equal_nan=True),(label,got,want)
  finite=np.isfinite(got)&np.isfinite(want)
  if finite.any():maximum=max(maximum,float(np.max(abs(got[finite]-want[finite]))))
  values+=got.size
 for label,expected,convergence in cases:
  mode,n,p,*_=label
  if mode==2:
   centers,labels,n_iter=expected;header=vector();compare(header,[n_iter,len(centers)],label,True)
  else:
   model,prediction=expected;centers=model.cluster_centers_indices_;labels=model.labels_
   compare(vector(),[p,model.n_iter_,int(convergence),len(centers)],label,True)
  compare(vector()-1,centers,label,True);compare(vector(),labels,label,True)
  if mode<2:
   compare(np.array([vector() for _ in range(n)]),model.affinity_matrix_,label)
   if mode==0:
    compare(vector(),prediction,label,True)
    actual=np.array([vector() for _ in range(len(centers))]).reshape(len(centers),p)
    compare(actual,model.cluster_centers_,label,True)
  by_mode[mode]=by_mode.get(mode,0)+1
 assert next(rows,None) is None
 assert all(sha(p)==v for p,v in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=len(cases),values_checked=values,max_absolute_error=maximum,warning_count=warning_count,accepted_by_mode=by_mode,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))
if __name__=='__main__':main()
