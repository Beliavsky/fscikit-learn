"""Raw SciPy EVR factors, without sign/basis alignment; supplemental residual checks."""
from pathlib import Path
import argparse,collections,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.linalg as la,scipy.linalg._flapack
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for n in [1,2,3,7,17,33,129]:
  for seed in [0,42]:
   r=np.random.RandomState(seed+n);a=r.normal(size=(n,n));a=(a+a.T)*.5
   for scenario in ['random','spd','repeated','diagonal','tiny','large','lower_only']:
    b=a.copy()
    if scenario=='spd':b=a@a.T+np.eye(n)*.2
    elif scenario=='repeated':
     q,_=np.linalg.qr(r.normal(size=(n,n)));values=np.repeat(np.arange((n+2)//3),3)[:n].astype(float)-1;b=(q*values)@q.T
    elif scenario=='diagonal':b=np.diag(np.arange(n,dtype=float)-n/2)
    elif scenario=='tiny':b*=1e-150
    elif scenario=='large':b*=1e150
    elif scenario=='lower_only':b[np.triu_indices(n,1)]=999.
    yield dict(n=n,seed=seed,scenario=scenario),b

def parse(stdout):
 lines=iter(stdout.splitlines());result={}
 for line in lines:
  field,m,n=line.split();result[field]=np.fromstring(next(lines),sep=' ').reshape(int(m),int(n),order='F')
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 paths=[Path(__file__),Path(la.__file__).parent/'_decomp.py',Path(scipy.linalg._flapack.__file__),Path(np._core._multiarray_umath.__file__)]
 frozen={str(path):sha(path) for path in paths};binary=sha(args.executable);requests=hashlib.sha256();differences=[];checks=[];groups=0
 for index,(case,a) in enumerate(fixtures()):
  values,vectors=la.eigh(a,driver='evr',lower=True)
  wire=str(len(a))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in a)+'\n';requests.update(wire.encode())
  p=subprocess.run([str(args.executable)],input=wire,text=True,capture_output=True);assert p.returncode==0,(case,p.stdout,p.stderr);got=parse(p.stdout)
  np.testing.assert_array_equal(got['preserved'],np.ones((1,3)),err_msg=str(case))
  for field,want in [('values',values.reshape(1,-1)),('vectors',vectors)]:
   actual=got[field];assert actual.shape==want.shape;groups+=1
   scale=max(abs(np.tril(a)+np.tril(a,-1).T).max(),np.finfo(float).tiny) if field=='values' else 1.
   if not np.allclose(actual,want,rtol=3e-11,atol=3e-11*scale,equal_nan=True):
    differences.append(dict(index=index,case=case,field=field,max_scaled_error=float(np.max(abs(actual-want))/(scale if field=='values' else 1.))))
  n=len(a);scale=max(abs(a).max(),np.finfo(float).tiny);lower=np.tril(a)+np.tril(a,-1).T;v=got['vectors'];s=got['values'].ravel()
  np.testing.assert_allclose(v.T@v,np.eye(n),rtol=3e-10,atol=3e-10,err_msg=str(case))
  np.testing.assert_allclose((v*(s/scale))@v.T,lower/scale,rtol=3e-10,atol=3e-10,err_msg=str(case))
  checks.append(dict(case=case,input_and_ieee_preserved=True,orthogonality=True,scaled_reconstruction=True))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(args.executable)==binary
 r=dict(status='validated_with_recorded_raw_basis_differences' if differences else 'passed',configurations=len(checks),source_groups=groups,native_contract_checks=len(checks),differences=differences,difference_groups=len(differences),difference_counts=dict(collections.Counter(v['field'] for v in differences)),checks=checks,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),sign_or_basis_substitution=False,scipy=scipy.__version__,numpy=np.__version__)
 args.report.write_text(json.dumps(r,indent=2)+'\n');print({key:value for key,value in r.items() if key not in ['checks','inputs','differences']})

if __name__=='__main__':main()
