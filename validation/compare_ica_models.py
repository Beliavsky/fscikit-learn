"""Raw Source FastICA fitted factors and responses, including wide/scaled inputs."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.decomposition import FastICA
import sklearn,sklearn.decomposition._fastica as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['metadata','components','mixing','whitening','unmixing','mean','fit','train','query','inverse']
def fixtures():
 for seed in [0,7]:
  for n,p in [(17,2),(31,3),(9,17),(129,1)]:
   rng=np.random.RandomState(seed+n+p);base=rng.laplace(size=(n,p));query=rng.normal(size=(3,p))
   for kind in ['regular','scaled','duplicate']:
    x=base.copy();q=query.copy()
    if kind=='scaled':x[:,-1]*=1.e-17;q[:,-1]*=1.e-17
    if kind=='duplicate' and p>1:x[:,-1]=x[:,0];q[:,-1]=q[:,0]
    for k in [1,0]:
     for solver in [0,1]:
      for algorithm in [0,1]:
       for whiten in [0,1]:
        for fun in [0,1]:
         for limit in [1,25]:
          yield dict(seed=seed,n=n,p=p,kind=kind,k=k,solver=solver,algorithm=algorithm,whiten=whiten,fun=fun,limit=limit,x=x,q=q)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();cases=[];warning_count=0
 for c in fixtures():
  x,q=c['x'],c['q'];label={k:v for k,v in c.items() if k not in ['x','q']}
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');model=FastICA(n_components=c['k'] or None,random_state=c['seed'],max_iter=c['limit'],tol=1.e-4,whiten_solver=['svd','eigh'][c['solver']],algorithm=['parallel','deflation'][c['algorithm']],whiten=['unit-variance','arbitrary-variance'][c['whiten']],fun=['logcosh','cube'][c['fun']])
   try:
    z=model.fit_transform(x);expected=dict(metadata=[model.n_iter_,len(model.components_),1],components=model.components_,mixing=model.mixing_,whitening=model.whitening_,unmixing=model._unmixing,mean=model.mean_,fit=z,train=model.transform(x),query=model.transform(q),inverse=model.inverse_transform(model.transform(q)))
   except (ValueError,ArithmeticError,np.linalg.LinAlgError) as e:expected=dict(error=str(e))
  warning_count+=len(caught)
  payload=f"{c['n']} {c['p']} {c['k']} 3 {c['seed']} {c['limit']} {c['solver']} {c['algorithm']} {c['whiten']} {c['fun']} .0001\n"+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n'
  cases.append((payload,label,expected))
 good=[c for c in cases if 'error' not in c[2]];bad=[c for c in cases if 'error' in c[2]];differences=[];groups=0;completed=0;max_errors={}
 while completed<len(good):
  chunk=good[completed:completed+32];proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True);rows=proc.stdout.splitlines();count=len(rows)//11
  for j in range(count):
   _,label,want=chunk[j];lines=rows[j*11:(j+1)*11];assert lines[0]==f'CASE {j+1}',lines[:2]
   for field,line in zip(FIELDS,lines[1:]):
    groups+=1;actual=np.fromstring(line,sep=' ');expected=np.asarray(want[field]).ravel(order='F')
    passed=actual.shape==expected.shape and (np.array_equal(actual,expected) if field=='metadata' else np.allclose(actual,expected,rtol=3.e-8,atol=3.e-8,equal_nan=True))
    if actual.shape==expected.shape:
     finite=np.isfinite(actual)&np.isfinite(expected);error=float(np.max(abs(actual[finite]-expected[finite])/(1+abs(expected[finite])),initial=0));max_errors[field]=max(max_errors.get(field,0),error)
    else:error=None
    if not passed:differences.append(dict(case=label,field=field,max_scaled_error=error))
  completed+=count
  if proc.returncode:differences.append(dict(case=good[completed][1],field='native rejected Source fit/response',diagnostic=proc.stderr[-1000:]));completed+=1
  else:assert count==len(chunk)
 for payload,label,want in bad:
  proc=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True)
  if not proc.returncode:differences.append(dict(case=label,field='native accepted Source rejection',diagnostic=want['error']))
 report=dict(configurations=len(cases),source_fits=len(good),source_rejections=len(bad),groups=groups,strict_parity=not differences,difference_groups=len(differences),differences=differences,max_scaled_errors=max_errors,source_warnings=warning_count,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
