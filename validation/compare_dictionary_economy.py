"""Unmodified Source batch SVD initialization and SparsePCA ridge transforms."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.decomposition import dict_learning,SparsePCA
import sklearn,scipy,sklearn.decomposition._dict_learning as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();cases=[]
 for seed in [0,7,42]:
  for n,p in [(9,3),(3,9),(7,7),(1,5),(5,1),(2,3)]:
   rng=np.random.RandomState(seed+n+p);base=rng.normal(size=(n,p));query=rng.normal(size=(3,p))
   for kind in ['regular','rank_one','zero','constant','scaled']:
    x=base.copy()
    if kind=='rank_one':x=np.arange(1,n+1)[:,None]*np.arange(1,p+1)[None,:]*1.
    if kind=='zero':x[:]=0
    if kind=='constant':x[:]=1
    if kind=='scaled':x[:,-1]*=1.e-17
    for k in sorted({1,min(n,p),min(n,p)+2}):
     with warnings.catch_warnings():
      warnings.simplefilter('ignore');code,dictionary,errors,it=dict_learning(x,k,alpha=.2,max_iter=0,method='cd',random_state=seed,return_n_iter=True)
     request=f'0 {n} {p} {k} 0 0 0 {seed} .2 .01\n'+' '.join(map(str,x.ravel(order='F')))+'\n'
     cases.append((request,dict(operation='initialization',seed=seed,n=n,p=p,k=k,kind=kind),['metadata','code','dictionary','errors'],[[n,p,k,it],code,dictionary,errors]))
    for k in [1,p+2]:
     for ridge in [0.,.01,1.]:
      with warnings.catch_warnings():
       warnings.simplefilter('ignore');m=SparsePCA(n_components=k,max_iter=0,method='cd',ridge_alpha=ridge,random_state=seed);z=m.fit_transform(x);t=m.transform(query)
      request=f'1 {n} {p} {k} 3 0 0 {seed} .2 {ridge}\n'+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,query.ravel(order='F')))+'\n'
      cases.append((request,dict(operation='sparse_pca',seed=seed,n=n,p=p,k=k,kind=kind,ridge=ridge),['metadata','mean','components','errors','train','query','inverse'],[[p,k,m.n_iter_],m.mean_,m.components_,m.error_,z,t,m.inverse_transform(t)]))
 # Direct components isolate the projection contract from dictionary optimization.
 for seed in [0,7,42]:
  for p,k in [(3,1),(3,3),(3,7),(9,2),(2,17)]:
   rng=np.random.RandomState(seed+p+k);x=rng.normal(size=(5,p));components=rng.normal(size=(k,p));mean=rng.normal(size=p)
   for kind in ['regular','zero','duplicate','scaled']:
    c=components.copy()
    if kind=='zero':c[:]=0
    if kind=='duplicate' and k>1:c[-1]=c[0]
    if kind=='scaled':c[-1]*=1.e-17
    for ridge in [0.,1.e-12,.01,1.]:
     m=SparsePCA(ridge_alpha=ridge);m.components_=c;m.mean_=mean;m.n_features_in_=p;m.n_components_=k
     with warnings.catch_warnings():
      warnings.simplefilter('ignore');z=m.transform(x);back=m.inverse_transform(z)
     request=f'2 5 {p} {k} 0 0 0 {seed} .2 {ridge}\n'+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,c.ravel(order='F')))+'\n'+' '.join(map(str,mean))+'\n'
     cases.append((request,dict(operation='projection',seed=seed,p=p,k=k,kind=kind,ridge=ridge),['metadata','transform','inverse'],[[5,p,k],z,back]))
 groups=0;differences=[];errors={};offset=0
 while offset<len(cases):
  chunk=cases[offset:offset+32];proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True);lines=iter(proc.stdout.splitlines())
  assert proc.returncode==0,(offset,proc.stderr[-2000:],proc.stdout[-500:])
  for j,(_,label,fields,wants) in enumerate(chunk):
   assert next(lines)==f'CASE {j+1}'
   for field,want in zip(fields,wants):
    actual=np.fromstring(next(lines),sep=' ');want=np.asarray(want).ravel(order='F');groups+=1
    passed=actual.shape==want.shape and (np.array_equal(actual,want) if field=='metadata' else np.allclose(actual,want,rtol=3.e-8,atol=3.e-8,equal_nan=True))
    error=float(np.max(abs(actual-want)/(1+abs(want)),initial=0)) if actual.shape==want.shape else None
    if error is not None:errors[field]=max(errors.get(field,0),error)
    if not passed:differences.append(dict(case=label,field=field,max_scaled_error=error))
  assert next(lines,None) is None;offset+=len(chunk)
 report=dict(configurations=len(cases),groups=groups,strict_parity=not differences,difference_groups=len(differences),differences=differences,max_scaled_errors=errors,sklearn=sklearn.__version__,scipy=scipy.__version__,source_sha256=sha(source.__file__),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
