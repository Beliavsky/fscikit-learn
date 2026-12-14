"""Raw RidgeCV dense/sparse spectral paths before/after LAPACK EVR, without certificates."""
from pathlib import Path
import argparse,collections,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.linalg._flapack,scipy.sparse as sp,sklearn
import sklearn.utils.sparsefuncs_fast
from sklearn.linear_model import RidgeCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SCORERS=[None,'r2','neg_mean_squared_error','neg_mean_absolute_error']

def fixtures():
 for (n,p),seed,intercept,weights,scoring,storage,gcv in itertools.product([(1,1),(2,3),(4,7),(7,3),(12,4)],[0,42],range(2),range(3),[0,2],range(5),[1,2]):
  yield dict(n=n,p=p,m=3,seed=seed,intercept=intercept,weights=weights,scoring=scoring,scenario='normal',storage=storage,gcv=gcv)
 for (n,p),intercept,scenario,storage,gcv in itertools.product([(2,3),(4,7),(7,3),(12,4)],range(2),['rank_deficient','constant','zero_weights','offset','tiny','large'],[0,2,4],[1,2]):
  yield dict(n=n,p=p,m=3,seed=42,intercept=intercept,weights=1,scoring=0,scenario=scenario,storage=storage,gcv=gcv)
 for (n,p),intercept,weights,storage in itertools.product([(4,7),(7,3)],range(2),[0,1],range(5)):
  yield dict(n=n,p=p,m=3,seed=42,intercept=intercept,weights=weights,scoring=0,scenario='normal',storage=storage,gcv=0)

def encode(a,storage):
 import scipy.sparse as sp
 if storage==0:return a
 if storage==1:return sp.csr_matrix(a)
 if storage==3:return sp.csc_matrix(a)
 n,p=a.shape;data=[];indices=[];ptr=[0]
 if storage==2:
  for row in a:
   for j in reversed(range(p)):indices.extend([j]*3);data.extend([.25*row[j],.75*row[j],0.])
   ptr.append(len(data))
  return sp.csr_matrix((data,indices,ptr),shape=a.shape)
 for j in range(p):
  for i in reversed(range(n)):indices.extend([i]*3);data.extend([.25*a[i,j],.75*a[i,j],0.])
  ptr.append(len(data))
 indices.extend([0,0]);data.extend([np.nan,np.nan])
 return sp.csc_matrix((data,indices,ptr),shape=a.shape)

def matrices(c):
 r=np.random.RandomState(c['seed']+713+c['p']);x=r.normal(size=(c['n'],c['p']));q=r.normal(size=(c['m'],c['p']));y=np.sin(np.arange(c['n'])+.3)+.2*r.normal(size=c['n']);w=r.uniform(.25,2,size=c['n']);alphas=np.array([.1,1.,10.])
 if c['weights']==2:w[:]=2.
 if c['scenario']=='constant':x[:]=.7;q[:]=1.1
 elif c['scenario']=='rank_deficient':
  for j in range(1,c['p']):x[:,j]=x[:,0]*(j+1);q[:,j]=q[:,0]*(j+1)
 elif c['scenario']=='zero_weights':w[::3]=0
 elif c['scenario']=='offset':x+=1e8;q+=1e8;y+=1e8
 elif c['scenario']=='tiny':x*=1e-100;q*=1e-100;alphas*=1e-200
 elif c['scenario']=='large':x*=1e150;q*=1e150;alphas*=1e300
 elif c['scenario']=='extreme':x*=1e160;q*=1e160;alphas*=1e300
 return x,y,w,q,alphas

def request(c,data):
 x,y,w,q,a=data
 return ' '.join(map(str,[c['n'],c['p'],c['m'],len(a),c['intercept'],c['weights'],c['scoring'],c['storage'],c['gcv']]))+'\n'+' '.join(format(v,'.17g') for v in a)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in x)+'\n'+' '.join(format(v,'.17g') for v in y)+'\n'+' '.join(format(v,'.17g') for v in w)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in q)+'\n'

def source(c,data):
 x,y,w,q,a=data;x=encode(x,c['storage']);q=encode(q,c['storage']);weight=None if c['weights']==0 else w if c['weights']==1 else float(w[0])
 options=dict(fit_intercept=bool(c['intercept']),gcv_mode=['auto','svd','eigen'][c['gcv']],scoring=SCORERS[c['scoring']],store_cv_results=True)
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore');model=RidgeCV(alphas=a.copy(),**options).fit(x,y,sample_weight=weight)
  scores=[RidgeCV(alphas=[alpha],**options).fit(x,y,sample_weight=weight).best_score_ for alpha in a]
  out=dict(coef=model.coef_.reshape(1,-1),intercept=np.array([[model.intercept_]]),alpha=np.array([[model.alpha_]]),best_score=np.array([[model.best_score_]]),scores=np.array(scores).reshape(1,-1),results=model.cv_results_,train=model.predict(x).reshape(-1,1),query=model.predict(q).reshape(-1,1),metadata=np.array([[model.n_features_in_,1,(1 if c['storage']==0 and (c['gcv']==1 or (c['gcv']==0 and c['n']>c['p'])) else 2)]]))
 return out

def parse(stdout):
 lines=iter(stdout.splitlines());out={}
 for line in lines:
  field,m,n=line.split();assert field not in out;out[field]=np.fromstring(next(lines),sep=' ').reshape(int(m),int(n),order='F')
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--baseline',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'linear_model/_ridge.py',root/'linear_model/_base.py',root/'utils/validation.py',Path(np._core._multiarray_umath.__file__),Path(scipy.linalg._flapack.__file__),Path(sp._sparsetools.__file__),Path(sklearn.utils.sparsefuncs_fast.__file__),root/'utils/sparsefuncs.py']
 inputs={str(p):sha(p) for p in paths};binaries={key:sha(exe) for key,exe in [('current',args.executable),('baseline',args.baseline)]};requests=hashlib.sha256();records={key:dict(groups=0,differences=[],rejections=[],source_rejection_outcomes=[]) for key in binaries};source_rejections=[];cases=[]
 for index,c in enumerate(fixtures()):
  data=matrices(c);wire=request(c,data);requests.update(wire.encode())
  try:want=source(c,data)
  except (ValueError,TypeError,OverflowError,ZeroDivisionError) as e:want=None;source_rejections.append(dict(index=index,case=c,error=type(e).__name__,message=str(e)))
  for label,exe in [('current',args.executable),('baseline',args.baseline)]:
   proc=subprocess.run([str(exe)],input=wire,text=True,capture_output=True);record=records[label]
   if want is None:
    record['source_rejection_outcomes'].append(dict(index=index,native_accepted=proc.returncode==0))
    assert proc.returncode and 'fscikit-learn:' in proc.stdout+proc.stderr and 'SIGFPE' not in proc.stdout+proc.stderr,(index,c,label,'Source rejection',proc.stdout,proc.stderr)
    continue
   if proc.returncode:
    if label=='current':raise AssertionError((index,c,proc.stdout[-1000:],proc.stderr[-2000:]))
    record['rejections'].append(dict(index=index,case=c,stdout=proc.stdout[-1000:],stderr=proc.stderr[-1000:]));continue
   got=parse(proc.stdout);assert got.keys()==want.keys(),(index,c,label,got.keys())
   for field,target in want.items():
    values=got[field];record['groups']+=1;assert values.shape==target.shape
    if field=='metadata':np.testing.assert_array_equal(values,target);continue
    patterns=all(np.array_equal(f(values),f(target)) for f in [np.isnan,np.isposinf,np.isneginf])
    same=patterns and (np.array_equal(values,target,equal_nan=True) if field=='alpha' else np.allclose(values,target,rtol=3e-8,atol=3e-8,equal_nan=True))
    if not same:
     finite=np.isfinite(values)&np.isfinite(target);error=float(np.max(abs(values[finite]-target[finite])/(1+abs(target[finite])))) if finite.any() else 0.
     record['differences'].append(dict(index=index,case=c,field=field,nonfinite_patterns_match=patterns,max_scaled_error=error))
  cases.append(c)
  if len(cases)%200==0:print(len(cases),'RidgeCV EVR configurations checked',flush=True)
 assert all(sha(path)==h for path,h in inputs.items()) and binaries=={key:sha(exe) for key,exe in [('current',args.executable),('baseline',args.baseline)]}
 keys=lambda label:{(d['index'],d['field']) for d in records[label]['differences']}
 common_indices={i for i in range(len(cases)) if i not in {r['index'] for r in records['baseline']['rejections']} and i not in {r['index'] for r in source_rejections}}
 current={v for v in keys('current') if v[0] in common_indices};baseline=keys('baseline')
 for label,record in records.items():record.update(difference_groups=len(record['differences']),difference_counts=dict(collections.Counter(d['field'] for d in record['differences'])))
 changes=dict(resolved=sorted(baseline-current),introduced=sorted(current-baseline),retained=sorted(current&baseline),newly_accepted=[r['index'] for r in records['baseline']['rejections']])
 report=dict(status='validated_with_recorded_raw_differences',configurations=len(cases),accepted=len(cases)-len(source_rejections),source_rejections=source_rejections,records=records,changes=changes,inputs=inputs,binaries=binaries,input_sha256=requests.hexdigest(),sign_or_basis_substitution=False,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({key:{k:v for k,v in record.items() if k not in ['differences','rejections','source_rejection_outcomes']} for key,record in records.items()});print('changes', {k:len(v) for k,v in changes.items()})

if __name__=='__main__':main()
