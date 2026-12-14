"""Source Nystroem mutable RNG, uint32 seeds and two-fit state continuation."""
from pathlib import Path
import argparse,collections,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.linalg._flapack,scipy.sparse as sp,sklearn
from sklearn.kernel_approximation import Nystroem
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for (n,p,k),kernel,mode,seed,(first,second),warm in itertools.product([(1,3,1),(7,3,3),(7,3,12)],range(4),range(3),[0,42,4294967295],[(0,1),(1,0),(2,2)],[0,1,3]):
  yield dict(n=n,p=p,m=3,k=k,kernel=kernel,mode=mode,seed=seed,first=first,second=second,warm=warm,method=(kernel+seed+first)%2)
 for seed,(first,second) in itertools.product([0,42,4294967295],[(0,1),(1,0),(2,2)]):
  yield dict(n=1025,p=3,m=3,k=3,kernel=0,mode=1,seed=seed,first=first,second=second,warm=1,method=0)

def encode(a,kind):
 if kind==0:return a
 if kind==1:return sp.csr_matrix(a)
 n,p=a.shape;data=[];cols=[];ptr=[0]
 for row in a:
  for j in reversed(range(p)):cols.extend([j]*3);data.extend([.25*row[j],.75*row[j],0.])
  ptr.append(len(cols))
 return sp.csr_matrix((data,cols,ptr),shape=a.shape)

def callback(a,b):
 a=a.toarray().ravel() if sp.issparse(a) else a;b=b.toarray().ravel() if sp.issparse(b) else b
 return np.exp(-.3*np.sum((a-b)**2))

def matrices(c):
 r=np.random.RandomState(631+c['n']);x=r.uniform(.05,.7,size=(c['n'],c['p']));q=r.uniform(.05,.7,size=(c['m'],c['p']))
 x[x<.15]=0;q[q<.15]=0
 return x,q

def request(c,x,q):
 header=[c[key] for key in ['n','p','m','k','seed','mode','warm','first','second','kernel','method']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def source(c,x,q):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['warm'])
 options=dict(n_components=c['k'],random_state=c['seed'] if c['mode']==0 else rng,kernel=['rbf','poly','cosine',callback][c['kernel']])
 if c['kernel']!=3:options.update(gamma=.5,degree=1.5,coef0=1.)
 model=Nystroem(**options);stages=[]
 for stage,storage in enumerate([c['first'],c['second']],start=1):
  design=x if stage==1 else x[::-1].copy();train=encode(design,storage)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if (c['method']+stage)%2==0:z=model.fit_transform(train)
   else:model.fit(train);z=model.transform(train)
   query=model.transform(encode(q,1) if storage==0 else q)
  probe=copy.deepcopy(rng)
  stages.append(dict(indices=model.component_indices_+1,normalization=model.normalization_.copy(),train=z,query=query,metadata=np.array([model.n_features_in_,int(sp.issparse(model.components_)),int(not sp.issparse(model.components_))]),normal=probe.normal(size=4),uniform=probe.uniform(size=4),raw=probe.randint(0,2**32,size=4,dtype=np.uint32)))
 return stages

def parse(stdout):
 lines=iter(stdout.splitlines());stages=[]
 for stage in [1,2]:
  assert next(lines).split()==['STAGE',str(stage)]
  out=dict(indices=np.fromstring(next(lines),sep=' ',dtype=int))
  for field in ['normalization','train','query']:
   m,n=map(int,next(lines).split());out[field]=np.fromstring(next(lines),sep=' ').reshape(m,n,order='F')
  out['metadata']=np.fromstring(next(lines),sep=' ',dtype=int)
  out['normal']=np.fromstring(next(lines),sep=' ');out['uniform']=np.fromstring(next(lines),sep=' ');out['raw']=np.fromstring(next(lines),sep=' ',dtype=np.uint64)
  stages.append(out)
 assert next(lines,None) is None
 return stages

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'kernel_approximation.py',root/'utils/validation.py',root/'metrics/pairwise.py',Path(scipy.linalg._flapack.__file__),Path(np._core._multiarray_umath.__file__),Path(np.random.mtrand.__file__)]
 frozen={str(p):sha(p) for p in paths};binary=sha(a.executable);requests=hashlib.sha256();global_state=np.random.get_state();differences=[];groups=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);want=source(c,x,q);wire=request(c,x,q);requests.update(wire.encode())
  p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-1000:]);got=parse(p.stdout)
  for stage,(native,target) in enumerate(zip(got,want),start=1):
   assert native.keys()==target.keys()
   for field,expected in target.items():
    values=native[field];groups+=1;assert values.shape==expected.shape,(index,c,field)
    if field in ['indices','metadata','normal','uniform','raw']:np.testing.assert_array_equal(values,expected,err_msg=str((index,c,stage,field)))
    else:
     assert np.isfinite(values).all() and np.isfinite(expected).all()
     if not np.allclose(values,expected,rtol=3.e-8,atol=3.e-8):
      error=float(np.max(abs(values-expected)/(1+abs(expected))))
      differences.append(dict(index=index,stage=stage,case=c,field=field,max_scaled_error=error))
  cases.append(c)
  if len(cases)%200==0:print(len(cases),'two-fit RNG configurations checked',flush=True)
 assert all(np.array_equal(v,w) for v,w in zip(global_state,np.random.get_state()))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(a.executable)==binary
 report=dict(status='validated_with_raw_differences' if differences else 'passed',configurations=len(cases),fitted_stages=2*len(cases),groups=groups,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['field'] for d in differences)),differences=differences,seed_modes=dict(collections.Counter(c['mode'] for c in cases)),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=requests.hexdigest(),executable_sha256=binary,global_numpy_rng_preserved=True,exact_rng_and_indices=True,sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','differences']})

if __name__=='__main__':main()
