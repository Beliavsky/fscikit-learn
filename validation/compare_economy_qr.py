"""Raw economic QR factors versus SciPy, including deficient and scaled inputs."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy
from scipy.linalg import qr
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 cases=[]
 for seed in [0,7,42]:
  for n,p in [(7,3),(3,7),(7,7),(1,5),(5,1),(0,3),(3,0),(0,0),(40,33),(33,40)]:
   base=np.random.RandomState(seed+n+p).normal(size=(n,p))
   for kind in ['normal','rank_one','zero','constant','scaled','tiny','large']:
    x=base.copy()
    if kind=='rank_one':x=np.arange(1,n+1)[:,None]*np.arange(1,p+1)[None,:]*1.
    if kind=='zero':x[:]=0
    if kind=='constant':x[:]=1
    if kind=='scaled' and p:x[:,-1]*=1.e-17
    if kind=='tiny':x*=1.e-250
    if kind=='large':x*=1.e250
    q,r=qr(x,mode='economic');request=f'{n} {p}\n'+' '.join(map(str,x.ravel(order='F')))+'\n'
    cases.append((request,dict(seed=seed,n=n,p=p,kind=kind),q))
 errors=[];maximum=0;groups=0
 for first in range(0,len(cases),24):
  chunk=cases[first:first+24];proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True);assert proc.returncode==0,proc.stderr[-2000:];lines=iter(proc.stdout.splitlines())
  for index,(_,c,want) in enumerate(chunk,1):
   assert next(lines)==f'CASE {index}';assert list(map(int,next(lines).split()))==list(want.shape);groups+=1
   got=np.fromstring(next(lines),sep=' ').reshape(want.shape,order='F');error=float(np.max(abs(got-want),initial=0));maximum=max(maximum,error);groups+=1
   if not np.allclose(got,want,atol=2.e-12,rtol=2.e-12):errors.append(dict(case=c,field='q',max_absolute_error=error))
   np.testing.assert_allclose(got.T@got,np.eye(got.shape[1]),atol=2.e-12,rtol=2.e-12);groups+=1
  assert next(lines,None) is None
 report=dict(configurations=len(cases),groups=groups,differences=errors,difference_groups=len(errors),max_absolute_error=maximum,scipy=scipy.__version__,source_sha256=sha(Path(scipy.__file__).parent/'linalg/_decomp_qr.py'),executable_sha256=sha(a.executable),validator_sha256=sha(__file__),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(len(cases),'QR configurations;',len(errors),'raw Q differences; orthogonality passed')
if __name__=='__main__':main()
