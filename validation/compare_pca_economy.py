"""Raw Source PCA full-solver comparison, with no sign/basis replay."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn, sklearn.decomposition._pca as source
from sklearn.decomposition import PCA
FIELDS=['metadata','solver','mean','components','singular','variance','ratio','noise','fit','train','query','inverse']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 cases=[];warnings_count=0
 for seed in [0,7,42]:
  for n,p in [(17,5),(5,17),(7,7),(2,9),(9,1),(1,4),(1,1)]:
   for kind in ['regular','zero','duplicate','offset']:
    rng=np.random.RandomState(seed);x=rng.normal(size=(n,p));q=rng.normal(size=(3,p))
    if kind=='zero':x[:]=0
    if kind=='duplicate' and p>1:x[:,-1]=x[:,0];q[:,-1]=q[:,0]
    if kind=='offset':x+=1.e8;q+=1.e8
    options=[('count',min(2,n,p)),('count',0),('zero',0),('variance',0)]
    if n>=p:options.append(('mle',0))
    for mode,k in options:
     for white in [False,True]:
      choice=(None if k==0 else k) if mode=='count' else 0 if mode=='zero' else .8 if mode=='variance' else 'mle'
      label=dict(n=n,p=p,seed=seed,kind=kind,mode=mode,k=k,whiten=white)
      with warnings.catch_warnings(record=True) as caught:
       warnings.simplefilter('always')
       model=PCA(n_components=choice,svd_solver='full',whiten=white)
       try:
        z=model.fit_transform(x)
        expected=dict(metadata=[n,p,model.n_components_],solver='full',mean=model.mean_,components=model.components_,singular=model.singular_values_,variance=model.explained_variance_,ratio=model.explained_variance_ratio_,noise=[model.noise_variance_],fit=z,train=model.transform(x),query=model.transform(q),inverse=model.inverse_transform(model.transform(q)))
       except (ValueError,TypeError,np.linalg.LinAlgError) as e:expected=dict(error=str(e))
      warnings_count+=len(caught)
      header=f"{n} {p} 3 {k} {int(white)} {['count','variance','mle','zero'].index(mode)} 0 .8"
      request=header+'\n'+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n'
      cases.append((request,label,expected))
 good=[c for c in cases if 'error' not in c[2]];differences=[];groups=0;max_errors={};completed=0
 while completed<len(good):
  chunk=good[completed:completed+32]
  proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True)
  rows=proc.stdout.splitlines();count=len(rows)//13
  for j in range(count):
   request,label,expected=chunk[j];lines=rows[j*13:j*13+13];assert lines[0]==f'CASE {j+1}',lines[:2]
   for field,line in zip(FIELDS,lines[1:]):
    groups+=1
    if field=='solver':
     if line.strip()!=expected[field]:differences.append(dict(case=label,field=field))
     continue
    actual=np.fromstring(line,sep=' ');want=np.asarray(expected[field]).ravel(order='F')
    ok=actual.shape==want.shape and np.allclose(actual,want,rtol=8.e-8,atol=8.e-8,equal_nan=True)
    if not ok:
     finite=np.isfinite(actual)&np.isfinite(want) if actual.shape==want.shape else np.zeros(0,dtype=bool)
     error=float(np.max(abs(actual[finite]-want[finite])/(1+abs(want[finite])))) if finite.any() else None
     differences.append(dict(case=label,field=field,max_scaled_error=error,actual_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),expected_sha256=hashlib.sha256(want.tobytes()).hexdigest()))
    if actual.shape==want.shape:
     finite=np.isfinite(actual)&np.isfinite(want)
     if finite.any():max_errors[field]=max(max_errors.get(field,0),float(np.max(abs(actual[finite]-want[finite])/(1+abs(want[finite])))))
  completed+=count
  if proc.returncode:
   differences.append(dict(case=good[completed][1],field='native rejected Source fit/response',diagnostic=proc.stderr[-2000:]));completed+=1
  else:assert count==len(chunk),(count,len(chunk),proc.stdout[-500:])
 rejects=[c for c in cases if 'error' in c[2]]
 for request,label,expected in rejects:
  proc=subprocess.run([str(a.executable)],input=request,text=True,capture_output=True)
  if proc.returncode==0:differences.append(dict(case=label,field='native accepted Source rejection',source=expected['error']))
 report=dict(configurations=len(cases),source_fits=len(good),source_rejections=len(rejects),comparison_groups=groups,strict_parity=not differences,difference_groups=len(differences),differences=differences,max_scaled_errors=max_errors,source_warnings=warnings_count,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
