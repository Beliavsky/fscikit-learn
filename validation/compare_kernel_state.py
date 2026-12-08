"""KernelPCA shared RandomState across dense/CSR, ARPACK and randomized fits."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
from collections import Counter
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import KernelPCA
from sklearn.metrics.pairwise import rbf_kernel

def fixtures():
 configs=[]
 for shape,seed,solver,which,entry,kernel,storage in itertools.product([(9,3),(17,4)],[0,42,4294967295],range(4),range(3),range(2),range(3),range(2)):
  if kernel==2 and storage==1:continue
  n,p=shape;configs.append(dict(n=n,p=p,seed=seed,solver=solver,k=[0,2,n+3][which],entry=entry,kernel=kernel,storage=storage,kind='base'))
 for n,k,storage in itertools.product([200,201],[2,10],range(2)):
  configs.append(dict(n=n,p=3,seed=42,solver=3,k=k,entry=1,kernel=1,storage=storage,kind='auto_boundary'))
 for solver,entry,which in itertools.product(range(4),range(2),range(2)):
  configs.append(dict(n=1,p=2,seed=42,solver=solver,k=[0,2][which],entry=entry,kernel=1,storage=0,kind='one_sample'))
 for index,c in enumerate(configs):
  n,p=c['n'],c['p'];data=np.random.RandomState(842+n+p);x=data.normal(size=(n,p))*.4;q=data.normal(size=(3,p))*.4
  if c['kernel']==2:q=rbf_kernel(q,x,gamma=.4);x=rbf_kernel(x,gamma=.4);p=n
  yield dict(c,index=index,p=p,prefix=[0,1,5][index%3],remove=index%2,power=[-1,0,3][(index//5)%3],inverse=int(c['storage']==0 and c['kernel']!=2 and index%3==0 and n>1),x=x,q=q)

def request(c):
 return ' '.join(str(c[k])for k in ['n','p','k','seed','prefix','entry','solver','storage','kernel','remove','power','inverse'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in [c['x'],c['q']])

def source(c):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['prefix']);fits=[];notes_seen=0
 x=csr_matrix(c['x'])if c['storage']else c['x'];q=csr_matrix(c['q'])if c['storage']else c['q']
 model=KernelPCA(n_components=None if c['k']==0 else c['k'],random_state=rng,kernel=['linear','rbf','precomputed'][c['kernel']],gamma=.4,eigen_solver=['dense','arpack','randomized','auto'][c['solver']],iterated_power='auto'if c['power']==-1 else c['power'],remove_zero_eig=bool(c['remove']),fit_inverse_transform=bool(c['inverse']))
 for _ in range(2):
  with warnings.catch_warnings(record=True)as notes:
   warnings.simplefilter('always')
   if c['entry']==0:model.fit(x);z=model.eigenvectors_*np.sqrt(model.eigenvalues_)
   else:z=model.fit_transform(x)
   train=model.transform(x);query=model.transform(q)
   dual=model.dual_coef_ if c['inverse']else np.empty((0,0));inverse=model.inverse_transform(query)if c['inverse']else np.empty((0,0))
  notes_seen+=len(notes);fits.append(dict(count=len(model.eigenvalues_),values=model.eigenvalues_.tolist(),vectors=model.eigenvectors_.tolist(),fit=z.tolist(),train=train.tolist(),query=query.tolist(),dual=dual.ravel(order='F').tolist(),inverse=inverse.ravel(order='F').tolist()))
 normal=rng.normal(size=8);raw=rng.randint(0,2**32,size=8,dtype=np.uint32)
 return dict(fits=fits,normal=normal.tolist(),raw=raw.astype(np.uint64).tolist(),warnings=notes_seen)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--cache',type=Path);args=ap.parse_args()
 assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3');root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),root/'src/sklearn_kernel_pca.f90',root/'src/sklearn_legacy_rng.f90',root/'app/reference_kernel_state_driver.f90',args.executable,
  Path(sklearn.__file__).parent/'decomposition/_kernel_pca.py',Path(sklearn.__file__).parent/'utils/extmath.py',Path(np.random.mtrand.__file__),Path(np.random._mt19937.__file__)]
 frozen={str(p.resolve()):sha(p)for p in files};provenance=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,validator_sha256=sha(__file__),official_sha256={str(p):sha(p)for p in files[-4:]});cache={}
 if args.cache and args.cache.exists():
  saved=json.loads(args.cache.read_text());assert saved['provenance']==provenance;cache=saved['cases']
 cases=list(fixtures());expected=[]
 for c in cases:
  key=hashlib.sha256(request(c).encode()).hexdigest()
  if key not in cache:cache[key]=source(c)
  expected.append(cache[key])
 if args.cache:args.cache.write_text(json.dumps(dict(provenance=provenance,cases=cache),separators=(',',':'))+'\n')
 payload=''.join(request(c)for c in cases);proc=subprocess.run([str(args.executable)],input=payload,text=True,capture_output=True);rows=iter(proc.stdout.splitlines());records=[];fields=Counter()
 for number,(c,want)in enumerate(zip(cases,expected),1):
  header=next(rows,None);assert header==f'CASE {number}',(number,header,proc.returncode,proc.stderr[-2000:]);native=dict(fits=[]);diff=[]
  for repeat,target in enumerate(want['fits']):
   count=int(next(rows));fit=dict(count=count,values=np.fromstring(next(rows),sep=' ').tolist(),vectors=np.fromstring(next(rows),sep=' ').reshape((c['n'],count),order='F').tolist(),fit=np.fromstring(next(rows),sep=' ').reshape((c['n'],count),order='F').tolist(),train=np.fromstring(next(rows),sep=' ').reshape((c['n'],count),order='F').tolist(),query=np.fromstring(next(rows),sep=' ').reshape((3,count),order='F').tolist(),dual=np.fromstring(next(rows),sep=' ').tolist(),inverse=np.fromstring(next(rows),sep=' ').tolist());native['fits'].append(fit)
   for field in ['count','values','fit','train','query','dual','inverse']:
    a=np.asarray(fit[field]);b=np.asarray(target[field]);passed=np.array_equal(a,b)if field=='count'else a.shape==b.shape and np.allclose(a,b,atol=3e-7,rtol=3e-7,equal_nan=True)
    if not passed:diff.append(dict(repeat=repeat,field=field));fields[field]+=1
   if count==target['count']and count:
    positive=np.asarray(target['values'])>1e-10
    if not np.allclose(np.asarray(fit['vectors'])[:,positive],np.asarray(target['vectors'])[:,positive],atol=3e-7,rtol=3e-7):diff.append(dict(repeat=repeat,field='positive_vectors'));fields['positive_vectors']+=1
  native['normal']=np.fromstring(next(rows),sep=' ').tolist();native['raw']=list(map(int,next(rows).split()))
  if not np.allclose(native['normal'],want['normal'],atol=3e-15,rtol=3e-15):diff.append(dict(field='rng_normal'));fields['rng_normal']+=1
  if native['raw']!=want['raw']:diff.append(dict(field='rng_raw'));fields['rng_raw']+=1
  records.append(dict(config={k:v for k,v in c.items()if k not in ['x','q']},native=native,source=want,differences=diff))
 assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr);assert frozen=={p:sha(p)for p in frozen}
 failures=[i for i,r in enumerate(records)if r['differences']];args.report.write_text(json.dumps(dict(configurations=len(records),fits=len(records)*2,failures=failures,field_failures=dict(fields),records=records,inputs_sha256=frozen,provenance=provenance,input_sha256=hashlib.sha256(payload.encode()).hexdigest()),indent=2)+'\n');print('Kernel state:',len(records),'configurations;',len(records)*2,'fits;',len(failures),'strict failures;',dict(fields));raise SystemExit(bool(failures))

if __name__=='__main__':main()
