"""Unmodified sklearn 1.6.1 _randomized_eigsh: raw factors and RNG continuation."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import _randomized_eigsh

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for n,k in [(9,3),(9,9),(9,15),(31,2)]:
  for kind in ['positive','indefinite','negative','zero','rank_one','repeated','opposite_repeated']:
   r=np.random.RandomState(812+n);q=np.linalg.qr(r.normal(size=(n,n)))[0]
   spectrum=np.linspace(9.,1.,n)
   if kind=='indefinite':spectrum[::2]*=-1
   if kind=='negative':spectrum*=-1
   if kind=='zero':spectrum[:]=0
   if kind=='rank_one':spectrum[1:]=0
   if kind=='repeated':spectrum[:]=3
   if kind=='opposite_repeated':spectrum[:]=3;spectrum[::2]*=-1
   x=(q*spectrum)@q.T
   for storage in [0,1]:
    for power,normalizer in [(0,'auto'),(1,'none'),(3,'LU'),(3,'QR'),(-1,'auto')]:
     for mode,seed,warm in [(0,42,0),(1,4294967295,0),(2,23,1)]:
      yield dict(n=n,k=k,kind=kind,storage=storage,power=power,normalizer=normalizer,mode=mode,seed=seed,warm=warm,extra=3),x
 for scale in [1.e-100,1.e100]:
  for norm in ['LU','QR']:
   x=np.diag(np.array([-9.,7.,5.,-3.,1.])*scale)
   yield dict(n=5,k=3,kind='scale',scale=scale,storage=1,power=3,normalizer=norm,mode=2,seed=42,warm=2,extra=3),x
 # Exercise default-seed bindings and raw duplicate/unsorted CSR storage.
 for storage in [0,1,2]:
  for mode in [2,3]:
   x=np.diag([-8.,7.,-6.,5.,-4.,3.,-2.,1.])
   yield dict(n=8,k=4,kind='raw_csr' if storage==2 else 'default',storage=storage,power=1,normalizer='auto',mode=mode,seed=0,warm=1,extra=2),x

def request(c,x):
 n=c['n'];header=[n,n,c['k'],c['power'],c['storage'],c['mode'],c['warm'],c['seed'],c['extra']]
 lines=[' '.join(map(str,header)),c['normalizer']];matrix=x
 if c['storage']==2:
  ptr=[0];cols=[];data=[]
  for i in range(n):
   cols.extend([i,(i+1)%n,i]);data.extend([x[i,i]*.25,0.,x[i,i]*.75]);ptr.append(len(cols))
  matrix=csr_matrix((data,cols,ptr),shape=(n,n))
  lines += [str(len(data)),' '.join(map(str,np.array(ptr)+1)),' '.join(map(str,np.array(cols)+1)),' '.join(map(str,data))]
 else:
  lines += [' '.join(format(v,'.17g') for v in row) for row in x]
  if c['storage']:matrix=csr_matrix(x)
 return '\n'.join(lines)+'\n',matrix

def parse(stdout):
 lines=iter(stdout.splitlines());out={}
 for name in ['values','vectors']:
  key,m,n=next(lines).split();assert key==name
  m,n=int(m),int(n);rows=[np.fromstring(next(lines),sep=' ') for _ in range(m)]
  out[name]=np.array(rows).reshape(m,n)
 if (line:=next(lines,None)) is not None:
  out['normal']=np.fromstring(line,sep=' ');out['uniform']=np.fromstring(next(lines),sep=' ');out['raw']=np.fromstring(next(lines),sep=' ',dtype=np.uint64)
 assert next(lines,None) is None
 out['values']=out['values'].ravel()
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 differences=[];groups=0;count=0;inputs=hashlib.sha256();max_errors={};residuals=[]
 for index,(c,x) in enumerate(fixtures()):
  text,matrix=request(c,x);inputs.update(text.encode());rng=np.random.RandomState(c['seed'])
  if c['mode']==2:rng.normal(size=c['warm'])
  state=rng if c['mode']==2 else (0 if c['mode']==3 else c['seed'])
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');values,vectors=_randomized_eigsh(matrix,c['k'],n_oversamples=c['extra'],n_iter='auto' if c['power']==-1 else c['power'],power_iteration_normalizer=c['normalizer'],random_state=state)
  want=dict(values=values,vectors=vectors)
  if c['mode']==2:want.update(normal=rng.normal(size=4),uniform=rng.uniform(size=4),raw=rng.randint(0,2**32,size=4,dtype=np.uint32))
  p=subprocess.run([str(a.executable)],input=text,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout,p.stderr)
  got=parse(p.stdout);assert got.keys()==want.keys()
  for field in want:
   groups+=1;assert got[field].shape==want[field].shape,(index,field)
   error=float(np.max(abs(got[field]-want[field])/(1+abs(want[field])))) if want[field].size else 0.
   max_errors[field]=max(max_errors.get(field,0),error)
   if field in ['normal','uniform','raw']:
    assert np.array_equal(got[field],want[field]),(index,c,field,'RNG continuation mismatch')
   elif not np.allclose(got[field],want[field],rtol=2.e-8,atol=2.e-8):differences.append(dict(index=index,case=c,field=field,max_scaled_error=error))
  np.testing.assert_allclose(got['vectors'].T@got['vectors'],np.eye(len(values)),rtol=3.e-10,atol=3.e-10)
  assert np.isfinite(got['values']).all() and np.isfinite(got['vectors']).all()
  scale=max(float(np.max(abs(x))),np.finfo(float).tiny)
  nr=float(np.linalg.norm((x/scale)@got['vectors']-got['vectors']*(got['values']/scale)))
  sr=float(np.linalg.norm((x/scale)@vectors-vectors*(values/scale)))
  if c['k']>=c['n'] and c['kind']!='opposite_repeated':assert nr<3.e-9,(c,nr)
  if nr>1.e-7 or sr>1.e-7:residuals.append(dict(index=index,case=c,native_scaled_residual=nr,source_scaled_residual=sr))
  count+=1
  if count%200==0:print(count,'randomized eigensolver configurations checked',flush=True)
 report=dict(status='validated_with_raw_differences' if differences else 'passed',configurations=count,groups=groups,structural_checks_passed=True,difference_groups=len(differences),differences=differences,max_scaled_errors=max_errors,approximation_or_degeneracy_residuals=residuals,sklearn=sklearn.__version__,scipy=scipy.__version__,executable_sha256=sha(a.executable),validator_sha256=sha(__file__),source_sha256=sha(Path(sklearn.__file__).parent/'utils/extmath.py'),input_sha256=inputs.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(count,'configurations;',groups,'groups;',len(differences),'raw differences')

if __name__=='__main__':main()
