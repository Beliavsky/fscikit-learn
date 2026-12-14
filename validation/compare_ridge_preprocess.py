"""Exact sklearn preprocessing means/centering across NumPy reduction boundaries."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.linear_model._base import _preprocess_data
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for n,p,seed,mode,scenario in itertools.product([1,7,8,9,17,127,128,129,257],[1,3,17],[0,42],range(3),['normal','offset','cancellation','tiny','large']):
  yield dict(n=n,p=p,seed=seed,mode=mode,scenario=scenario)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 root=Path(sklearn.__file__).parent
 inputs={str(p):sha(p) for p in [Path(__file__),root/'linear_model/_base.py',root/'utils/_array_api.py',Path(np.__file__),Path(np.lib._function_base_impl.__file__),Path(np._core._methods.__file__),Path(np._core._multiarray_umath.__file__)]};binary=sha(args.executable)
 groups=exact=legacy=0;differences=[];requests=hashlib.sha256();count=0
 for index,c in enumerate(fixtures()):
  n,p=c['n'],c['p'];r=np.random.RandomState(1703+c['seed']+p+n);x=r.normal(size=(n,p));y=r.normal(size=n);w=r.uniform(.2,2.,n)
  if c['scenario']=='offset':x+=1e8;y+=1e8
  elif c['scenario']=='tiny':x*=1e-150;y*=1e-150
  elif c['scenario']=='large':x*=1e150;y*=1e150
  elif c['scenario']=='cancellation':
   x[::4]=1e16;x[2::4]=-1e16;y[::4]=1e16;y[2::4]=-1e16
  if c['mode']==1:w[1::3]=0
  elif c['mode']==2:w[:]=2
  frame=lambda a:' '.join(format(v,'.17g') for v in a)+'\n'
  wire=f'{n} {p}\n'+''.join(frame(row) for row in x)+frame(y)+frame(w);requests.update(wire.encode())
  plain=_preprocess_data(x.copy(),y.copy(),fit_intercept=True,sample_weight=None)
  weighted=_preprocess_data(x.copy(),y.copy(),fit_intercept=True,sample_weight=w)
  want=dict(y_mean=np.array([[plain[3]]]),y_weighted_mean=np.array([[weighted[3]]]),x_mean=plain[2].reshape(1,-1),centered=plain[0],x_weighted_mean=weighted[2].reshape(1,-1),weighted_centered=weighted[0],mass=np.array([[w.sum()]]),preserved=np.ones((1,1)))
  old_sum=np.float64(0);old_mass=np.float64(0)
  for a,b in zip(y,w):old_sum+=a*b;old_mass+=b
  legacy+=int(old_sum/old_mass!=weighted[3])
  proc=subprocess.run([str(args.executable)],input=wire,text=True,capture_output=True);assert proc.returncode==0,(c,proc.stdout,proc.stderr)
  lines=iter(proc.stdout.splitlines());got={}
  for line in lines:
   field,m,k=line.split();assert field not in got;got[field]=np.fromstring(next(lines),sep=' ').reshape(int(m),int(k),order='F')
  assert got.keys()==want.keys()
  for field,target in want.items():
   actual=got[field];groups+=1;assert actual.shape==target.shape
   if np.array_equal(actual,target,equal_nan=True):exact+=1
   else:diff=abs(actual-target);differences.append(dict(index=index,case=c,field=field,max_absolute_error=float(diff.max(initial=0))))
  count+=1
  if count%100==0:print(count,'preprocessing configurations checked',flush=True)
 assert all(sha(p)==h for p,h in inputs.items()) and sha(args.executable)==binary
 result=dict(status='validated_with_recorded_raw_differences' if differences else 'passed',configurations=count,groups=groups,exact_groups=exact,difference_groups=len(differences),difference_counts=dict(collections.Counter(d['field'] for d in differences)),differences=differences,legacy_sequential_weighted_target_disagreements=legacy,inputs=inputs,executable_sha256=binary,input_sha256=requests.hexdigest(),sklearn=sklearn.__version__,numpy=np.__version__,no_substitutions=True)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['differences','inputs']})

if __name__=='__main__':main()
