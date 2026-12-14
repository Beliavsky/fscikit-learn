"""Direct sklearn CSC projections, inactive storage, inverse queries and RNGs."""
from pathlib import Path
import argparse,collections,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.sparse as sp,scipy.linalg._flapack,sklearn
from sklearn.random_projection import GaussianRandomProjection,SparseRandomProjection
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def config(n,p,k,pair,mode,seed,warm,first,second,stored,cache,density):
 return dict(n=n,p=p,m=3,k=k,pair=pair,mode=mode,seed=seed,warm=warm,first=first,second=second,stored=stored,cache=cache,density=density,method=(seed+first+pair)%4)

def fixtures():
 pairs=[(1,1),(2,3),(3,2)]
 for (n,p,k),mode,seed,warm,(a,b),cache in itertools.product([(4,1,1),(7,3,2),(5,7,4),(2,31,3)],range(3),[0,42,4294967295],[0,1],pairs,range(2)):
  yield config(n,p,k,0,mode,seed,warm,a,b,0,cache,-1.)
 for (n,p,k),density,mode,seed,warm,(a,b),stored in itertools.product([(4,1,1),(5,7,4),(3,101,3),(2,257,2)],[-1.,.001,.5,1.],range(3),[0,42,4294967295],[0,1],pairs,range(2)):
  yield config(n,p,k,1,mode,seed,warm,a,b,stored,(seed+a)%2,density)
 for pair,(n,p,k),density,mode,seed,warm,(a,b),stored in itertools.product([2,3],[(5,7,3),(2,101,2)],[.2,1.],[1,2],[0,42,4294967295],[0,1],pairs,range(2)):
  yield config(n,p,k,pair,mode,seed,warm,a,b,stored,(seed+a)%2,density)
 for pair,seed,cache in itertools.product([0,1],[0,42,4294967295],range(2)):
  for stored in ([0,1] if pair else [0]):yield config(2,100,0,pair,1,seed,1,3,1,stored,cache,-1.)
 for seed,(a,b),stored in itertools.product([0,42,4294967295],pairs,range(2)):
  yield config(2,101,3,1,1,seed,1,a,b,stored,0,1.e-310)

def encode(a,storage):
 if storage==0:return a
 if storage==1:return sp.csc_matrix(a)
 n,p=a.shape;data=[];rows=[];ptr=[0]
 for j in range(p):
  for i in reversed(range(n)):rows.extend([i]*3);data.extend([.25*a[i,j],.75*a[i,j],0.])
  ptr.append(len(data))
 if storage==3:rows.extend([0,0]);data.extend([np.nan,np.nan])
 return sp.csc_matrix((data,rows,ptr),shape=a.shape)


def matrices(c):
 r=np.random.RandomState(319+c['p']);x=r.normal(size=(c['n'],c['p']))*.2;q=r.normal(size=(c['m'],c['p']))*.2
 x[abs(x)<.1]=0;q[abs(q)<.1]=0
 return x,q

def request(c,x,q):
 keys=['n','p','m','k','pair','seed','mode','warm','first','second','stored','cache','method']
 return ' '.join(str(c[key]) for key in keys)+'\n'+str(c['density'])+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def source(c,x,q):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['warm']);state=c['seed'] if c['mode']==0 else rng
 options=dict(n_components=c['k'] or 'auto',eps=.9,random_state=state,compute_inverse_components=bool(c['cache']))
 gaussian=GaussianRandomProjection(**options);sparse=SparseRandomProjection(**options,density='auto' if c['density']==-1 else c['density'])
 dense=lambda a:a.toarray() if sp.issparse(a) else np.asarray(a)
 stages=[]
 for stage,storage in enumerate([c['first'],c['second']],start=1):
  kind=0 if c['pair']==0 else 1 if c['pair']==1 else stage-1 if c['pair']==2 else 2-stage
  model=sparse if kind else gaussian;model.n_components=c['k']+stage-1 if c['k'] else 'auto'
  design=x if stage==1 else x[::-1].copy();train=encode(design,storage)
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore');z=model.fit_transform(train)
   query=model.transform(encode(q,1) if storage==0 else q);back=model.inverse_transform(encode(dense(query),2 if storage==2 else 1))
  components=dense(model.components_);ptr=cols=data=np.empty((1,0))
  if kind and c['stored']:
   component=sp.csr_matrix(model.components_);ptr=(component.indptr+1).reshape(1,-1);cols=(component.indices+1).reshape(1,-1);data=component.data.reshape(1,-1)
  probe=copy.deepcopy(rng)
  stages.append(dict(components=components,train=dense(z),query=dense(query),inverse=dense(back),ptr=ptr,cols=cols,data=data,metadata=np.array([model.n_components_,model.n_features_in_,c['cache']]),normal=probe.normal(size=4),uniform=probe.uniform(size=4),raw=probe.randint(0,2**32,size=4,dtype=np.uint32)))
 return stages

def parse(stdout):
 lines=iter(stdout.splitlines());stages=[]
 for stage in [1,2]:
  assert next(lines).split()==['STAGE',str(stage)];out={}
  for field in ['components','train','query','inverse','ptr','cols','data']:
   m,n=map(int,next(lines).split());out[field]=np.fromstring(next(lines),sep=' ').reshape(m,n,order='F')
  out['metadata']=np.fromstring(next(lines),sep=' ',dtype=int)
  out['normal']=np.fromstring(next(lines),sep=' ');out['uniform']=np.fromstring(next(lines),sep=' ');out['raw']=np.fromstring(next(lines),sep=' ',dtype=np.uint64)
  stages.append(out)
 assert next(lines,None) is None
 return stages

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'random_projection.py',root/'utils/validation.py',Path(np._core._multiarray_umath.__file__),Path(np.random.mtrand.__file__),Path(scipy.linalg._flapack.__file__)]
 frozen={str(p):sha(p) for p in paths};binary=sha(a.executable);requests=hashlib.sha256();global_state=np.random.get_state();diffs=[];groups=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);want=source(c,x,q);wire=request(c,x,q);requests.update(wire.encode())
  p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-1000:]);got=parse(p.stdout)
  for stage,(native,target) in enumerate(zip(got,want),start=1):
   assert native.keys()==target.keys()
   for field,expected in target.items():
    values=native[field];groups+=1;assert values.shape==expected.shape,(index,c,field)
    if field in ['components','ptr','cols','data','metadata','normal','uniform','raw']:np.testing.assert_array_equal(values,expected,err_msg=str((index,c,stage,field)))
    elif not np.allclose(values,expected,rtol=3.e-8,atol=3.e-8,equal_nan=True):
     finite=np.isfinite(expected);error=float(np.max(abs(values[finite]-expected[finite])/(1+abs(expected[finite])))) if finite.any() else 0.
     diffs.append(dict(index=index,stage=stage,case=c,field=field,max_scaled_error=error))
  cases.append(c)
  if len(cases)%400==0:print(len(cases),'projection state configurations checked',flush=True)
 assert all(np.array_equal(v,w) for v,w in zip(global_state,np.random.get_state()))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(a.executable)==binary
 report=dict(status='validated_with_raw_differences' if diffs else 'passed',configurations=len(cases),fitted_stages=2*len(cases),groups=groups,difference_groups=len(diffs),difference_counts=dict(collections.Counter(d['field'] for d in diffs)),differences=diffs,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=requests.hexdigest(),executable_sha256=binary,global_numpy_rng_preserved=True,exact_components_storage_and_rng=True,sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['inputs','differences']})

if __name__=='__main__':main()
