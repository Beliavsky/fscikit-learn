"""Source RBF/skewed feature maps: shared RNG streams, uint32 and refitting."""
from pathlib import Path
import argparse,collections,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy.sparse as sp,sklearn
from sklearn.kernel_approximation import RBFSampler,SkewedChi2Sampler
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for (n,p,k),pair,mode,seed,warm,(first,second),scaled in itertools.product([(5,1,1),(7,3,5),(4,4,2),(3,31,17)],range(4),range(3),[0,42,4294967295],[0,1,3],[(0,1),(1,0),(2,2)],range(2)):
  yield dict(n=n,p=p,m=3,k=k,pair=pair,mode=mode,seed=seed,warm=warm,first=first,second=second,scaled=scaled,method=(pair+seed+first)%2,scenario='normal')
 for pair,seed,(first,second) in itertools.product(range(4),[0,42,4294967295],[(0,1),(1,0),(2,2)]):
  yield dict(n=2,p=625,m=3,k=3,pair=pair,mode=1,seed=seed,warm=1,first=first,second=second,scaled=1,method=0,scenario='wide')
 for seed,(first,second) in itertools.product([0,42,4294967295],[(0,1),(1,0),(2,2)]):
  yield dict(n=2,p=3,m=3,k=3,pair=0,mode=1,seed=seed,warm=1,first=first,second=second,scaled=1,method=0,scenario='huge')

def encode(a,kind):
 if kind==0:return a
 if kind==1:return sp.csr_matrix(a)
 n,p=a.shape;data=[];cols=[];ptr=[0]
 for row in a:
  for j in reversed(range(p)):cols.extend([j]*3);data.extend([.25*row[j],.75*row[j],0.])
  ptr.append(len(cols))
 return sp.csr_matrix((data,cols,ptr),shape=a.shape)

def matrices(c):
 r=np.random.RandomState(531+c['p']);x=r.uniform(.05,.7,size=(c['n'],c['p']));q=r.uniform(.05,.7,size=(c['m'],c['p']))
 x[x<.15]=0;q[q<.15]=0
 if c['scenario']=='huge':x[:]=1.e308
 return x,q

def request(c,x,q):
 keys=['n','p','m','k','pair','seed','mode','warm','first','second','scaled','method']
 return ' '.join(str(c[key]) for key in keys)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def source(c,x,q):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['warm']);state=c['seed'] if c['mode']==0 else rng
 rbf=RBFSampler(n_components=c['k'],random_state=state,gamma='scale' if c['scaled'] else .7)
 skewed=SkewedChi2Sampler(n_components=c['k'],random_state=state)
 stages=[]
 for stage,storage in enumerate([c['first'],c['second']],start=1):
  kind=0 if c['pair']==0 else 1 if c['pair']==1 else stage-1 if c['pair']==2 else 2-stage
  model=rbf if kind==0 else skewed;model.n_components=c['k']+stage-1
  design=x if stage==1 else x[::-1].copy();train=encode(design,storage) if kind==0 else design
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   if (c['method']+stage)%2==0:z=model.fit_transform(train)
   else:model.fit(train);z=model.transform(train)
   query=model.transform(encode(q,1) if kind==0 and storage==0 else q)
  probe=copy.deepcopy(rng)
  stages.append(dict(weights=model.random_weights_.copy(),offset=model.random_offset_.reshape(1,-1).copy(),train=z,query=query,metadata=np.array([model.n_features_in_,kind,model.n_components,model._gamma if kind==0 else 0.]),normal=probe.normal(size=4),uniform=probe.uniform(size=4),raw=probe.randint(0,2**32,size=4,dtype=np.uint32)))
 return stages

def parse(stdout):
 lines=iter(stdout.splitlines());stages=[]
 for stage in [1,2]:
  assert next(lines).split()==['STAGE',str(stage)];out={}
  for field in ['weights','offset','train','query']:
   m,n=map(int,next(lines).split());out[field]=np.fromstring(next(lines),sep=' ').reshape(m,n,order='F')
  for field in ['metadata','normal','uniform']:out[field]=np.fromstring(next(lines),sep=' ')
  out['raw']=np.fromstring(next(lines),sep=' ',dtype=np.uint64);stages.append(out)
 assert next(lines,None) is None
 return stages

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'kernel_approximation.py',root/'utils/validation.py',Path(np._core._multiarray_umath.__file__),Path(np.random.mtrand.__file__)]
 frozen={str(p):sha(p) for p in paths};binary=sha(a.executable);requests=hashlib.sha256();global_state=np.random.get_state();differences=[];groups=nonfinite=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);want=source(c,x,q);wire=request(c,x,q);requests.update(wire.encode())
  p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-1000:]);got=parse(p.stdout)
  for stage,(native,target) in enumerate(zip(got,want),start=1):
   assert native.keys()==target.keys()
   for field,expected in target.items():
    values=native[field];groups+=1;assert values.shape==expected.shape,(index,c,field)
    if field in ['normal','uniform','raw']:np.testing.assert_array_equal(values,expected,err_msg=str((index,c,stage,field)))
    else:
     if field=='metadata':np.testing.assert_array_equal(values[:3],expected[:3])
     assert np.array_equal(np.isnan(values),np.isnan(expected)),(index,c,stage,field,'NaN pattern')
     assert np.array_equal(np.isposinf(values),np.isposinf(expected)) and np.array_equal(np.isneginf(values),np.isneginf(expected)),(index,c,stage,field,'Inf pattern')
     if not np.isfinite(expected).all():nonfinite+=1
     if not np.allclose(values,expected,rtol=3.e-11,atol=3.e-11,equal_nan=True):
      finite=np.isfinite(expected);error=float(np.max(abs(values[finite]-expected[finite])/(1+abs(expected[finite])))) if finite.any() else 0.
      differences.append(dict(index=index,stage=stage,case=c,field=field,max_scaled_error=error))
  cases.append(c)
  if len(cases)%400==0:print(len(cases),'shared Fourier RNG configurations checked',flush=True)
 assert all(np.array_equal(v,w) for v,w in zip(global_state,np.random.get_state()))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(a.executable)==binary
 report=dict(status='validated_with_raw_differences' if differences else 'passed',configurations=len(cases),fitted_stages=2*len(cases),groups=groups,nonfinite_groups=nonfinite,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['field'] for d in differences)),differences=differences,sampler_pairs=dict(collections.Counter(c['pair'] for c in cases)),sklearn=sklearn.__version__,numpy=np.__version__,inputs=frozen,input_sha256=requests.hexdigest(),executable_sha256=binary,global_numpy_rng_preserved=True,exact_rng=True,sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','differences']})

if __name__=='__main__':main()
