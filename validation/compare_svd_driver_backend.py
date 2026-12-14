"""Direct economy DGESVD/DGESDD versus SciPy factors and mathematical checks."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy
from scipy.linalg import svd
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();cases=[]
 for driver in ['gesdd','gesvd']:
  for seed in [0,7,42]:
   for n,p in [(9,3),(3,9),(7,7),(1,5),(5,1),(40,33),(33,40)]:
    base=np.random.RandomState(seed+n+p).normal(size=(n,p))
    for kind in ['normal','rank_one','zero','repeated','scaled','tiny','large']:
     x=base.copy()
     if kind=='rank_one':x=np.arange(1,n+1)[:,None]*np.arange(1,p+1)[None,:]*1.
     if kind=='zero':x[:]=0
     if kind=='repeated':x=np.eye(n,p)
     if kind=='scaled':x[:,-1]*=1.e-17
     if kind=='tiny':x*=1.e-250
     if kind=='large':x*=1.e250
     u,s,vt=svd(x,full_matrices=False,lapack_driver=driver)
     request=f'{n} {p} {driver}\n'+' '.join(map(str,x.ravel(order='F')))+'\n'
     cases.append((request,dict(driver=driver,seed=seed,n=n,p=p,kind=kind),x,[s,u,vt]))
 differences=[];groups=0;maxima={};residual=0
 for first in range(0,len(cases),16):
  chunk=cases[first:first+16];proc=subprocess.run([str(a.executable)],input=''.join(v[0] for v in chunk),text=True,capture_output=True);assert proc.returncode==0,(first,proc.stderr[-2000:]);lines=iter(proc.stdout.splitlines())
  for index,(_,label,x,expected) in enumerate(chunk,1):
   assert next(lines)==f'CASE {index}';n=label['n'];p=label['p'];r=min(n,p)
   assert list(map(int,next(lines).split()))==[n,r,p];groups+=1
   got=[np.fromstring(next(lines),sep=' '),np.fromstring(next(lines),sep=' ').reshape((n,r),order='F'),np.fromstring(next(lines),sep=' ').reshape((r,p),order='F')]
   scale=max(float(np.max(abs(x))),1.e-300)
   np.testing.assert_allclose(got[0]/scale,expected[0]/scale,rtol=3.e-10,atol=3.e-10)
   np.testing.assert_allclose(got[1].T@got[1],np.eye(r),rtol=3.e-10,atol=3.e-10)
   np.testing.assert_allclose(got[2]@got[2].T,np.eye(r),rtol=3.e-10,atol=3.e-10)
   reconstructed=(got[1]*(got[0]/scale))@got[2];error=float(np.max(abs(reconstructed-x/scale),initial=0));residual=max(residual,error);assert error<3.e-10,(label,error)
   for field,actual,want in zip(['s','u','vt'],got,expected):
    groups+=1;error=float(np.max(abs(actual-want)/(1+abs(want)),initial=0));maxima[field]=max(maxima.get(field,0),error)
    if not np.allclose(actual,want,rtol=3.e-10,atol=3.e-10):differences.append(dict(case=label,field=field,max_scaled_error=error))
  assert next(lines,None) is None
 report=dict(configurations=len(cases),groups=groups,difference_groups=len(differences),differences=differences,structural_checks_passed=True,max_scaled_errors=maxima,max_scaled_reconstruction=residual,scipy=scipy.__version__,source_sha256=sha(Path(scipy.__file__).parent/'linalg/_decomp_svd.py'),executable_sha256=sha(a.executable),validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(v[0] for v in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(len(cases),'direct SVD backend configurations;',len(differences),'raw factor differences; structural checks passed')
if __name__=='__main__':main()
