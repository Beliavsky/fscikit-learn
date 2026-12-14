"""Unconditioned scipy SVD whitening and pinv factors."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import svd,pinv
import scipy
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();cases=[]
 for seed in [0,7,42]:
  for n,p in [(1,1),(1,7),(2,2),(2,9),(3,17),(7,65),(17,3)]:
   rng=np.random.RandomState(seed);base=rng.normal(size=(n,p))
   for kind in ['regular','zero','duplicate','scaled']:
    x=base.copy()
    if kind=='zero':x[:]=0
    if kind=='duplicate' and n>1:x[-1]=x[0]
    if kind=='scaled':x[-1]*=1.e-17
    want=pinv(x,check_finite=False)
    request=f'{n} {p} 1 1\n'+' '.join(map(str,x.ravel(order='F')))+'\n';cases.append((request,dict(n=n,p=p,seed=seed,kind=kind,operation='mixing'),want))
  for n,p in [(17,2),(31,3),(9,17),(129,1)]:
   x=rng.normal(size=(n,p));x-=x.mean(0)
   for kind in ['regular','scaled']:
    data=x.copy()
    if kind=='scaled':data[:,-1]*=1.e-17
    u,s,_=svd(data.T,full_matrices=False);u*=np.sign(u[0]);k=min(2,n,p);want=(u/s).T[:k]
    request=f'{n} {p} {k} 0\n'+' '.join(map(str,data.ravel(order='F')))+'\n';cases.append((request,dict(n=n,p=p,k=k,seed=seed,kind=kind,operation='whitening'),want))
 for value in [0.,np.finfo(float).eps,2*np.finfo(float).eps,4*np.finfo(float).eps]:
  x=np.diag([1.,value]);cases.append(('2 2 1 1\n'+' '.join(map(str,x.ravel(order='F')))+'\n',dict(kind='cutoff',value=value,operation='mixing'),pinv(x)))
 proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in cases),text=True,capture_output=True,check=True);rows=proc.stdout.splitlines();assert len(rows)==3*len(cases)
 errors={};differences=[]
 for i,(_,label,want) in enumerate(cases):
  assert rows[3*i]==f'CASE {i+1}' and tuple(map(int,rows[3*i+1].split()))==want.shape
  actual=np.fromstring(rows[3*i+2],sep=' ').reshape(want.shape,order='F')
  error=float(np.max(abs(actual-want)/(1+abs(want)),initial=0));errors[label['operation']]=max(errors.get(label['operation'],0),error)
  if not np.allclose(actual,want,atol=3.e-10,rtol=3.e-10):differences.append(dict(case=label,max_scaled_error=error))
 report=dict(configurations=len(cases),groups=len(cases),strict_parity=not differences,differences=differences,max_scaled_errors=errors,scipy=scipy.__version__,numpy=np.__version__,validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert not differences
if __name__=='__main__':main()
