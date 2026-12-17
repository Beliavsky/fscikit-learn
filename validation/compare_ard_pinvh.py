"""Actual SciPy pinvh comparisons across spectra, scales and lower-triangle inputs."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.linalg import pinvh

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--blocked',action='store_true');ap.add_argument('--scaled',action='store_true');a=ap.parse_args()
 assert sys.version_info[:3]==(3,13,3) and (np.__version__,scipy.__version__)==('2.2.6','1.15.3')
 records=[];maximum=0.;binary=hashlib.sha256(a.executable.read_bytes()).hexdigest()
 cases=[]
 for n in ([129] if a.blocked else [1,2,7,33] if a.scaled else [1,2,3,7,16,33]):
  rng=np.random.default_rng(620+n);q=np.linalg.qr(rng.normal(size=(n,n)))[0]
  for scale in ([1.e-307,1.e300] if a.scaled else [1.e-100,1.e-24,1.,1.e24,1.e100]):
   for kind in range(5):
    eigen=np.linspace(.3,2.,n)
    if kind==1:eigen[::2]*=-1
    if kind==2:eigen[:(n+1)//2]=0
    if kind==3:eigen[:]=0
    matrix=(q*eigen)@q.T
    if kind==4:
     matrix=np.eye(n)
     if n>1:matrix[-1,-1]=n*np.finfo(float).eps
    # scipy validates the entire input but reads only its lower triangle.
    matrix=matrix*scale;matrix[np.triu_indices(n,1)]+=17*scale
    cases.append((n,scale,kind,matrix))
 cases.append((0,1.,0,np.empty((0,0))))
 for index,(n,scale,kind,matrix) in enumerate(cases):
  inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out')
  with inp.open('w') as f:f.write(str(n)+'\n');np.savetxt(f,matrix,fmt='%.17g')
  p=subprocess.run([a.executable,inp,out],capture_output=True,text=True)
  source,rank=pinvh(matrix,return_rank=True)
  differences=[];error=None
  if p.returncode: differences.append('native_exit')
  else:
   got=np.fromstring(out.read_text().strip(),sep=' ').reshape((n,n),order='F')
   norm=np.max(abs(source),initial=0.) or 1.
   error=float(np.max(abs(got-source)/norm,initial=0.));maximum=max(maximum,error)
   if not np.allclose(got/norm,source/norm,rtol=3e-8,atol=3e-8,equal_nan=False):differences.append('inverse')
  records.append(dict(index=index,n=n,scale=scale,kind=kind,source_rank=int(rank),scaled_error=error,differences=differences,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
 assert hashlib.sha256(a.executable.read_bytes()).hexdigest()==binary
 report=dict(configurations=len(records),rtol=3e-8,atol=3e-8,normalization='maximum absolute Source inverse entry (one for all-zero inverse)',maximum_scaled_error=maximum,
             failures=[r['index'] for r in records if r['differences']],records=records,native_sha256=binary,validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print('SciPy pinvh',len(records),'cases; failures',report['failures'],flush=True);raise SystemExit(bool(report['failures']))

if __name__=='__main__':main()
