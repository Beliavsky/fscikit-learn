"""Pinned SciPy upper factors and a captured blocked triangular regression."""
from pathlib import Path
import io,itertools,json
import numpy as np,scipy,sklearn
from scipy.linalg.lapack import dpotrf,dtrtrs
import compare_batch_triangular as triangular
OUT=Path(__file__).resolve().parents[1]/'validation/results/calibration_factor_final'

def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True)
 old=triangular.OUT;triangular.OUT=OUT
 try:summary=triangular.oracle()
 finally:triangular.OUT=old
 # A 2-row solve followed by a 1-row cross-block update, from calibration.
 a=np.array([[1.8137377020257637,-2.6481237134097197,-.5690882214842302],
             [0.,.38812586102028357,.06665518150064828],[0.,0.,.6376775870945696]])
 b=np.array([[.019986050087920804,-0.,-0.],[-.029183123288684665,.10111017218639595,-0.],
             [-.005870440891181212,.15735813282774694,.36746851106786055]])
 expected,info=dtrtrs(a,b,trans=1);p=OUT/'reference.txt';lines=p.read_text().splitlines()
 lines[0]=str(int(lines[0])+1);lines+=['3 3 2 0 1']+[' '.join(format(float(v),'.17g')for v in x.ravel(order='F'))for x in [a,b,expected]]
 p.write_text('\n'.join(lines)+'\n');summary['configurations']+=1;summary['accepted']+=1
 summary['inventory'].append(dict(n=3,nrhs=3,padding=2,info=int(info),exact=True))
 cases=[]
 for n,seed,scale in itertools.product([1,2,3,4,5,7,8,9,10,16,20,32],[7,77,611],[1e-4,1.,1e4]):
  rng=np.random.RandomState(seed+n);x=rng.normal(size=(n,n));a=(x.T@x+np.eye(n))*scale
  cases.append((a,(n+seed)%3,False))
 for n in [1,2,3,7,10]:
  for pivot in range(n):
   a=np.eye(n);a[pivot,pivot]=-1.;cases.append((a,2,False))
 a=np.eye(3);a[1,1]=np.nan;cases.append((a,1,False))
 a=np.array([[10.651334634454843,32.43525817989474,4.72850104543498],
             [0.,105.46001047610666,16.874924145719312],[0.,0.,4.511599517441164]])
 cases.append((a,2,True));stream=io.StringIO();stream.write(str(len(cases))+'\n');records=[]
 for a,pad,exact in cases:
  expected,info=dpotrf(a,lower=0,clean=0);n=len(a)
  stream.write(f'{n} {pad} {info} {int(exact)}\n')
  for x in [a,expected]:stream.write(' '.join(format(float(v),'.17g')for v in x.ravel(order='F'))+'\n')
  records.append(dict(n=n,padding=pad,info=int(info),exact=exact))
 (OUT/'factors.txt').write_text(stream.getvalue());summary['factors']=dict(configurations=len(cases),inventory=records)
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

if __name__=='__main__':
 r=oracle();print(r['configurations'],'triangular and',r['factors']['configurations'],'factor cases')
