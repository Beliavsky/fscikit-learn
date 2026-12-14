"""Nystroem real degrees, Source query lifecycle and quiet nonfinite results."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.linalg._flapack,sklearn
from scipy.sparse import csr_matrix
from sklearn.kernel_approximation import Nystroem
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def config(**kw):
 return dict(n=9,p=4,m=3,k=3,seed=42,train=0,query=0,kernel=0,degree=1.5,query_degree=1.5,gamma=.5,coef0=1.,kind='normal')|kw

def fixtures():
 for (n,p,k),d,kernel,train,query,seed in itertools.product([(9,4,3),(7,3,12)],[1.,1.25,1.5,2.,2.5,3.75,7.5],[0,1],range(3),range(3),[0,42]):
  yield config(n=n,p=p,k=k,degree=d,query_degree=d,kernel=kernel,train=train,query=query,seed=seed)
 for kernel,train,query,d in itertools.product([0,1],range(3),range(3),[1.5,3.25,8.]):
  yield config(kind='live',degree=2.5,query_degree=d,kernel=kernel,train=train,query=query)
 for kernel,train,query,d in itertools.product([0,1],range(3),range(3),[1.5,2.5,3.75]):
  yield config(kind='zero',coef0=0.,degree=d,query_degree=d,kernel=kernel,train=train,query=query)
  yield config(kind='negative_query',degree=d,query_degree=d,kernel=kernel,train=train,query=query,n=1,p=2,k=1,coef0=0.)
 for kernel,train,d in itertools.product([0,1],range(3),[1.5,2.5,3.75]):
  yield config(kind='negative_fit',degree=d,query_degree=d,kernel=kernel,train=train,n=3,p=2,k=3,coef0=0.,gamma=1.)
 for kernel,train,query,kind in itertools.product([0,1],range(3),range(3),['huge_degree_unit','overflow_query','nan_query']):
  degree=1.e100 if kind=='huge_degree_unit' else 2.5
  yield config(kind=kind,degree=degree,query_degree=degree,kernel=kernel,train=train,query=query,n=1,p=2,k=1,gamma=1.)
 for kernel,train in itertools.product([0,1],range(3)):
  yield config(kind='overflow_fit',degree=1024.,query_degree=1024.,kernel=kernel,train=train,n=1,p=2,k=1,gamma=1.)
 for kernel,train,d in itertools.product(range(5),range(3),[0.,.5,-1.,float('nan'),float('inf'),-float('inf')]):
  yield config(kind='invalid_fit',degree=d,query_degree=d,kernel=kernel,train=train,n=3,p=3,k=3)
 for kernel,train,query,d in itertools.product([0,2],range(3),range(3),[0.,-1.,float('nan'),float('inf'),-float('inf')]):
  yield config(kind='query_bounds',degree=2.5,query_degree=d,kernel=kernel,train=train,query=query,n=1,p=2,k=1,gamma=1.)
 for kernel,train,query,d in itertools.product([0,1],range(3),range(3),[0.,-1.,float('nan'),float('inf'),-float('inf')]):
  yield config(kind='zero_query_base',degree=2.5,query_degree=d,kernel=kernel,train=train,query=query,n=1,p=2,k=1,gamma=1.,coef0=0.)
 for kernel,train in itertools.product([3,4],range(3)):
  yield config(kind='callback_precomputed_degree',kernel=kernel,train=train,n=3,p=3,k=3,gamma=-1.,coef0=1.)

def raw(a):
 n,p=a.shape;data=[];cols=[];ptr=[0]
 for row in a:
  for j in reversed(range(p)):cols.extend([j]*3);data.extend([.25*row[j],.75*row[j],0.])
  ptr.append(len(cols))
 return csr_matrix((data,cols,ptr),shape=a.shape)

def matrices(c):
 r=np.random.RandomState(732+c['n']+c['p']);x=r.uniform(0.,.6,size=(c['n'],c['p']));q=r.uniform(0.,.6,size=(c['m'],c['p']))
 x[x<.2]=0;q[q<.2]=0
 if c['n']==1:x[:]=1;q[:]=.5
 if c['kind']=='zero':x[:]=0;q[:]=0
 if c['kind']=='negative_fit':x=np.array([[1.,0.],[-1.,0.],[0.,1.]])
 if c['kind']=='negative_query':q[:]=-1
 if c['kind']=='huge_degree_unit':x[:]=0;q[:]=0
 if c['kind']=='overflow_query':q[:]=1.e200
 if c['kind']=='nan_query':q[:]=-1.e200
 if c['kind']=='zero_query_base':q[:]=0
 if c['kernel']==3:x=np.eye(c['n']);q=np.ones((c['m'],c['n']))
 return x,q

def callback(a,b):
 a=a.toarray().ravel() if hasattr(a,'toarray') else a
 b=b.toarray().ravel() if hasattr(b,'toarray') else b
 return a@b+1

def source(c,x,q):
 encode=lambda a,kind:a if kind==0 else csr_matrix(a) if kind==1 else raw(a)
 opts=dict(kernel=['poly','polynomial','rbf','precomputed',callback][c['kernel']],n_components=c['k'],random_state=c['seed'],degree=c['degree'])
 if c['kernel']<3:opts.update(gamma=None if c['gamma']==-1 else c['gamma'],coef0=c['coef0'])
 model=Nystroem(**opts);z=model.fit_transform(encode(x,c['train']));model.degree=c['query_degree'];t=model.transform(encode(q,c['query']))
 return dict(indices=model.component_indices_+1,normalization=model.normalization_,train=z,query=t)

def request(c,x,q):
 header=[c[k] for k in ['n','p','m','k','seed','train','query','kernel']]
 control=[c[k] for k in ['degree','query_degree','gamma','coef0']]
 return ' '.join(map(str,header))+'\n'+' '.join(map(str,control))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def parse(stdout):
 lines=iter(stdout.splitlines());n=int(next(lines));out=dict(indices=np.fromstring(next(lines),sep=' ',dtype=int));assert len(out['indices'])==n
 for field in ['normalization','train','query']:
  m,n=map(int,next(lines).split());out[field]=np.fromstring(next(lines),sep=' ').reshape(m,n,order='F')
 assert next(lines,None) is None
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 dependencies=[Path(__file__),Path(sklearn.__file__).parent/'kernel_approximation.py',Path(sklearn.__file__).parent/'metrics/pairwise.py',Path(sklearn.__file__).parent/'utils/_param_validation.py',Path(scipy.linalg._flapack.__file__),Path(np._core._multiarray_umath.__file__),a.executable]
 frozen={str(p):sha(p) for p in dependencies};inputs=hashlib.sha256();differences=[];accepted=rejected=groups=nonfinite=0;rejections=[];cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);wire=request(c,x,q);inputs.update(wire.encode());error=None
  try:
   with warnings.catch_warnings(),np.errstate(all='ignore'):
    warnings.simplefilter('ignore');want=source(c,x,q)
  except ValueError as exc:error=type(exc).__name__
  p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
  if error:
   assert p.returncode and 'fscikit-learn:' in p.stdout+p.stderr and 'SIGFPE' not in p.stdout+p.stderr,(index,c,error,p.stdout,p.stderr)
   rejected+=1;rejections.append(dict(index=index,case=c,source_error=error))
  else:
   assert p.returncode==0,(index,c,p.stdout,p.stderr);got=parse(p.stdout);accepted+=1
   for field,target in want.items():
    groups+=1;values=got[field];assert values.shape==target.shape,(index,field)
    if field=='indices':np.testing.assert_array_equal(values,target);continue
    assert np.array_equal(np.isnan(values),np.isnan(target)),(index,c,field,'NaN pattern')
    assert np.array_equal(np.isposinf(values),np.isposinf(target)) and np.array_equal(np.isneginf(values),np.isneginf(target)),(index,c,field,'Inf pattern')
    if not np.isfinite(target).all():nonfinite+=1
    if not np.allclose(values,target,rtol=3.e-8,atol=3.e-8,equal_nan=True):
     mask=np.isfinite(target);err=float(np.max(abs(values[mask]-target[mask])/(1+abs(target[mask])))) if mask.any() else 0.
     differences.append(dict(index=index,case=c,field=field,max_scaled_error=err))
  cases.append(c)
  if (index+1)%200==0:print(index+1,'real-degree configurations checked',flush=True)
 assert all(sha(path)==h for path,h in frozen.items())
 report=dict(status='validated_with_raw_differences' if differences else 'passed',configurations=len(cases),accepted=accepted,rejected=rejected,groups=groups,nonfinite_groups=nonfinite,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['field'] for d in differences)),differences=differences,rejections=rejections,configurations_by_kind=dict(collections.Counter(c['kind'] for c in cases)),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=inputs.hexdigest(),sign_or_basis_substitution=False)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print({key:value for key,value in report.items() if key not in ['differences','rejections','inputs']})

if __name__=='__main__':main()
