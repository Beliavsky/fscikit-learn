"""Direct SciPy sparse scaling/products and sklearn RidgeGCV mean ordering."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.sparse as sp,sklearn,sklearn.utils.sparsefuncs_fast
from sklearn.utils.sparsefuncs import mean_variance_axis
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for (n,p),style,seed,mode,scenario in itertools.product([(3,1),(5,4),(7,17),(3,129),(129,3)],range(3),[0,42],range(3),['normal','offset','tiny','large']):
  yield dict(n=n,p=p,style=style,seed=seed,mode=mode,scenario=scenario)

def data(c):
 r=np.random.RandomState(1101+c['seed']+c['p']);a=r.normal(size=(c['n'],c['p']));a[abs(a)<.4]=0
 if c['scenario']=='offset':a+=1e8
 elif c['scenario']=='tiny':a*=1e-150
 elif c['scenario']=='large':a*=1e150
 if c['style']==0:x=sp.csr_matrix(a)
 else:
  values=[];cols=[];ptr=[0]
  for row in a:
   for j in reversed(range(c['p'])):
    if c['style']==1:values.extend([.25*row[j],.75*row[j],0.])
    else:values.extend([1e8,row[j],-1e8])
    cols.extend([j]*3)
   ptr.append(len(values))
  x=sp.csr_matrix((values,cols,ptr),shape=a.shape)
 scale=np.sqrt(r.uniform(.2,2.,c['n']))
 if c['mode']==1:scale[::3]=0
 elif c['mode']==2:scale[:]=np.sqrt(2.)
 return x,scale

def payload(x,scale):
 frame=lambda a:' '.join(format(v,'.17g') for v in a)+'\n'
 return f'{x.shape[0]} {x.shape[1]} {len(x.data)}\n'+frame(x.indptr+1)+frame(x.indices+1)+frame(x.data)+frame(scale)

def source(x,scale):
 s=(sp.diags(scale)@x).tocsr();weighted=(sp.diags(scale)@s).tocsr();mean,_=mean_variance_axis(weighted,axis=0);mass=scale.dot(scale);n=x.shape[0]
 return dict(ptr=(s.indptr+1).reshape(1,-1),cols=(s.indices+1).reshape(1,-1),data=s.data.reshape(1,-1),gram_raw=(x@x.T).toarray(),cov_raw=(x.T@x).toarray(),gram_scaled=(s@s.T).toarray(),cov_scaled=(s.T@s).toarray(),gram_mean=(mean*(n/mass)).reshape(1,-1),cov_mean=((mean*n)/mass).reshape(1,-1),mass=np.array([[mass]]),sum=np.array([[np.sum(x.data)]]),preserved=np.ones((1,3)))

def parse(stdout):
 lines=iter(stdout.splitlines());out={}
 for line in lines:
  field,m,n=line.split();out[field]=np.fromstring(next(lines),sep=' ').reshape(int(m),int(n),order='F')
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 root=Path(sklearn.__file__).parent;paths=[Path(__file__),root/'utils/sparsefuncs.py',Path(sklearn.utils.sparsefuncs_fast.__file__),Path(sp._sparsetools.__file__),Path(np._core._multiarray_umath.__file__)]
 inputs={str(p):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();differences=[];groups=exact=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,scale=data(c);want=source(x,scale);wire=payload(x,scale);requests.update(wire.encode());p=subprocess.run([str(args.executable)],input=wire,text=True,capture_output=True)
  assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-1500:]);got=parse(p.stdout);assert got.keys()==want.keys()
  for field,target in want.items():
   actual=got[field];groups+=1;assert actual.shape==target.shape,(index,c,field)
   if field in ['ptr','cols','preserved']:np.testing.assert_array_equal(actual,target);continue
   if np.array_equal(actual,target,equal_nan=True):exact+=1;continue
   bound=max(float(np.max(abs(target),initial=0)),np.finfo(float).tiny)
   if not np.allclose(actual,target,rtol=3e-12,atol=3e-12*bound,equal_nan=True):differences.append(dict(index=index,case=c,field=field,max_scaled_error=float(np.max(abs(actual-target),initial=0)/bound)))
  cases.append(c)
  if len(cases)%100==0:print(len(cases),'sparse moment configurations checked',flush=True)
 assert all(sha(path)==h for path,h in inputs.items()) and sha(args.executable)==binary
 r=dict(status='validated_with_recorded_raw_differences' if differences else 'passed',configurations=len(cases),groups=groups,exact_numeric_groups=exact,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['field'] for d in differences)),differences=differences,inputs=inputs,executable_sha256=binary,input_sha256=requests.hexdigest(),scipy=scipy.__version__,sklearn=sklearn.__version__,numpy=np.__version__,no_substitutions=True)
 args.report.write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ['differences','inputs']})

if __name__=='__main__':main()
