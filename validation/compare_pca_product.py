"""Direct projection/inverse product and mean reductions against NumPy."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 cases=[]
 for n in [1,2,3,4,7,8,17,129,257]:
  for p in [1,2,3,4,5,7,8,16,17,31,32,33,64,65]:
   if n>17 and p!=1:continue
   for k in [1,2,3,4,5,7,8]:
    for offset in [0.,1.e8]:
     for mode in [0,1]:
      rng=np.random.RandomState(n+p+k);a=rng.normal(size=(n,p))+offset;b=np.asfortranarray(rng.normal(size=(k,p)))
      right=b.T if mode==0 else np.asfortranarray(b.T)
      want=(a@right).ravel(order='F');mean=a.mean(0)
      payload=f'{n} {p} {k} {mode}\n'+' '.join(map(str,a.ravel(order='F')))+'\n'+' '.join(map(str,b.ravel(order='F')))+'\n'
      cases.append((payload,dict(n=n,p=p,k=k,offset=offset,mode=mode),want,mean))
 exact=0;mean_exact=0;max_error=0;different=[]
 for start in range(0,len(cases),64):
  chunk=cases[start:start+64];proc=subprocess.run([str(args.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True,check=True)
  rows=proc.stdout.splitlines();assert len(rows)==3*len(chunk)
  for i,(_,label,want,mean) in enumerate(chunk):
   assert rows[3*i]==f'CASE {i+1}'
   got=np.fromstring(rows[3*i+1],sep=' ');gm=np.fromstring(rows[3*i+2],sep=' ')
   np.testing.assert_allclose(got,want,atol=3.e-13,rtol=3.e-13,err_msg=str(label));np.testing.assert_array_equal(gm,mean,err_msg=str(label))
   error=float(np.max(abs(got-want)/(1+abs(want)),initial=0));max_error=max(max_error,error)
   same=np.array_equal(got,want);exact+=same;mean_exact+=np.array_equal(gm,mean)
   if not same:different.append(dict(**label,max_scaled_error=error))
 report=dict(status='passed',configurations=len(cases),exact_products=int(exact),exact_means=int(mean_exact),max_scaled_error=max_error,rounding_differences=different,numpy=np.__version__,validator_sha256=sha(__file__),executable_sha256=sha(args.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rounding_differences'},indent=2))
if __name__=='__main__':main()
