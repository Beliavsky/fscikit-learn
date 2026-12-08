"""SciPy 1.15.3 DTRTRS references for the calibration compact-factor solve."""
from pathlib import Path
import io,itertools,json,hashlib
import numpy as np,scipy,sklearn
from scipy.linalg.lapack import dtrtrs
OUT=Path(__file__).resolve().parents[1]/'validation/results/batch_triangular'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);cases=[]
 for n,nrhs,seed in itertools.product([1,2,3,4,7,10,16,20],[1,2,3,7],[3,71]):
  rng=np.random.RandomState(seed+n);a=np.triu(.03*rng.normal(size=(n,n)));a[np.diag_indices(n)]=1+rng.uniform(size=n);b=rng.normal(size=(n,nrhs))
  cases.append((a,b,(seed+n)%3,False))
 for n,nrhs in itertools.product([2,3,10],[1,2]):
  a=np.eye(n);a[n//2,n//2]=0;cases.append((a,np.ones((n,nrhs)),2,False))
 # Captured compact 2x2 system whose batched arithmetic changes the optimizer.
 a=np.array([[4.60417560885029, 0.5590474953299838], [0.0, 2.521173123014645]]);b=np.array([[0.9454702699151898, -0.0], [1.084110923348165, 3.3344240091230737]]);cases.append((a,b,3,True))
 stream=io.StringIO();stream.write(str(len(cases))+'\n');records=[]
 for a,b,pad,exact in cases:
  expected,info=dtrtrs(a,b,trans=1);n,nrhs=b.shape
  stream.write(f'{n} {nrhs} {pad} {info} {int(exact)}\n')
  for value in [a,b,expected]:stream.write(' '.join(format(float(v),'.17g') for v in value.ravel(order='F'))+'\n')
  records.append(dict(n=n,nrhs=nrhs,padding=pad,info=info,exact=exact))
 (OUT/'reference.txt').write_text(stream.getvalue());r=dict(configurations=len(cases),accepted=len(cases),rejected=[],versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),inventory=records)
 (OUT/'source_summary.json').write_text(json.dumps(r,indent=2)+'\n');return r
if __name__=='__main__':print(oracle()['configurations'],'triangular solve cases')
