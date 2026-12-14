"""Source PolynomialCountSketch mutable RNG and dense/CSR/CSC storage routes."""
from pathlib import Path
import argparse,collections,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn
from sklearn.kernel_approximation import PolynomialCountSketch
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for (n,p,d,k),coef0,(first,second),mode,seed,warm in itertools.product([(3,1,1,1),(5,3,2,3),(4,4,3,8),(2,7,2,17)],[0.,.7,-.3],[(0,3),(3,0),(1,4),(4,2),(2,5),(5,1)],range(3),[0,42,4294967295],[0,1]):
  yield dict(n=n,p=p,m=3,degree=d,k=k,coef0=coef0,gamma=.7,first=first,second=second,mode=mode,seed=seed,warm=warm,method=(seed+first+d)%2)
 for seed,(first,second),coef0 in itertools.product([0,42,4294967295],[(0,3),(1,4),(5,2)],[0.,.7]):
  yield dict(n=2,p=625,m=3,degree=3,k=17,coef0=coef0,gamma=0. if coef0==0 else .7,first=first,second=second,mode=1,seed=seed,warm=1,method=0)

def encode(a,storage):
 if storage==0:return a
 if storage==1:return sp.csr_matrix(a)
 if storage==3:return sp.csc_matrix(a)
 data=[];indices=[];ptr=[0]
 outer=a if storage==2 else a.T
 for vector in outer:
  for index in reversed(range(len(vector))):indices.extend([index]*3);data.extend([.25*vector[index],.75*vector[index],0.])
  ptr.append(len(data))
 if storage==5:data.append(np.nan);indices.append(0)
 constructor=sp.csr_matrix if storage==2 else sp.csc_matrix
 return constructor((data,indices,ptr),shape=a.shape)

def matrices(c):
 r=np.random.RandomState(341+c['p']);x=r.normal(size=(c['n'],c['p']))*.2;q=r.normal(size=(c['m'],c['p']))*.2
 x[abs(x)<.1]=0;q[abs(q)<.1]=0
 return x,q

def request(c,x,q):
 keys=['n','p','m','degree','k','seed','mode','warm','first','second','method']
 return ' '.join(str(c[key]) for key in keys)+'\n'+f"{c['gamma']} {c['coef0']}\n"+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def source(c,x,q):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['warm'])
 model=PolynomialCountSketch(degree=c['degree'],n_components=c['k'],gamma=c['gamma'],coef0=c['coef0'],random_state=c['seed'] if c['mode']==0 else rng)
 stages=[]
 for stage,storage in enumerate([c['first'],c['second']],start=1):
  model.degree=c['degree']+stage-1;model.n_components=c['k']+stage-1
  design=x if stage==1 else x[::-1].copy();train=encode(design,storage)
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   if (c['method']+stage)%2==0:z=model.fit_transform(train)
   else:model.fit(train);z=model.transform(train)
   query=model.transform(encode(q,(storage+2)%6))
  probe=copy.deepcopy(rng)
  stages.append(dict(hash=model.indexHash_.copy(),bits=model.bitHash_.copy(),train=z,query=query,metadata=np.array([model.n_features_in_,model._n_features_out]),normal=probe.normal(size=4),uniform=probe.uniform(size=4),raw=probe.randint(0,2**32,size=4,dtype=np.uint32)))
 return stages

def parse(stdout):
 lines=iter(stdout.splitlines());stages=[]
 for stage in [1,2]:
  assert next(lines).split()==['STAGE',str(stage)];out={}
  for field in ['hash','bits','train','query']:
   m,n=map(int,next(lines).split());out[field]=np.fromstring(next(lines),sep=' ').reshape(m,n,order='F')
  out['metadata']=np.fromstring(next(lines),sep=' ',dtype=int)
  out['normal']=np.fromstring(next(lines),sep=' ');out['uniform']=np.fromstring(next(lines),sep=' ');out['raw']=np.fromstring(next(lines),sep=' ',dtype=np.uint64)
  stages.append(out)
 assert next(lines,None) is None
 return stages

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'kernel_approximation.py',root/'utils/validation.py',Path(np._core._multiarray_umath.__file__),Path(np.random.mtrand.__file__),Path(scipy.fft._pocketfft.pypocketfft.__file__)]
 frozen={str(p):sha(p) for p in paths};binary=sha(a.executable);requests=hashlib.sha256();global_state=np.random.get_state();diffs=[];groups=nonfinite=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);want=source(c,x,q);wire=request(c,x,q);requests.update(wire.encode())
  p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-1000:]);got=parse(p.stdout)
  for stage,(native,target) in enumerate(zip(got,want),start=1):
   assert native.keys()==target.keys()
   for field,expected in target.items():
    values=native[field];groups+=1;assert values.shape==expected.shape,(index,c,field)
    if field in ['hash','bits','metadata','normal','uniform','raw']:np.testing.assert_array_equal(values,expected,err_msg=str((index,c,stage,field)))
    else:
     assert np.array_equal(np.isnan(values),np.isnan(expected)),(index,c,stage,field,'NaN pattern')
     assert np.array_equal(np.isposinf(values),np.isposinf(expected)) and np.array_equal(np.isneginf(values),np.isneginf(expected)),(index,c,stage,field,'Inf pattern')
     if not np.isfinite(expected).all():nonfinite+=1
     if not np.allclose(values,expected,rtol=3.e-8,atol=3.e-8,equal_nan=True):
      finite=np.isfinite(expected);error=float(np.max(abs(values[finite]-expected[finite])/(1+abs(expected[finite])))) if finite.any() else 0.
      diffs.append(dict(index=index,stage=stage,case=c,field=field,max_scaled_error=error))
  cases.append(c)
  if len(cases)%200==0:print(len(cases),'CountSketch state/storage configurations checked',flush=True)
 assert all(np.array_equal(v,w) for v,w in zip(global_state,np.random.get_state()))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(a.executable)==binary
 report=dict(status='validated_with_raw_differences' if diffs else 'passed',configurations=len(cases),fitted_stages=2*len(cases),groups=groups,nonfinite_groups=nonfinite,difference_groups=len(diffs),difference_counts=dict(collections.Counter(d['field'] for d in diffs)),differences=diffs,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=requests.hexdigest(),executable_sha256=binary,global_numpy_rng_preserved=True,exact_hashes_and_rng=True,sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','differences']})

if __name__=='__main__':main()
