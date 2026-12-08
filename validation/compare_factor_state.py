"""FactorAnalysis shared RandomState, including zero-factor randomized fitting."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
from collections import Counter
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from sklearn.decomposition import FactorAnalysis
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import linear_sum_assignment

def fixtures():
 for index,(shape,seed,solver,which,rotation,entry,limit)in enumerate(itertools.product(
  [(19,3),(5,9),(1,4)],[0,42,4294967295],range(2),range(5),range(3),range(2),[1,4])):
  n,p=shape;data=np.random.RandomState(619+n+p);x=data.normal(size=(n,p))*.7+np.arange(p)*.2
  q=data.normal(size=(3,p))*.3+np.arange(p)*.2;k=[-1,0,1,min(n,p),p+3][which]
  yield dict(index=index,n=n,p=p,k=k,seed=seed,prefix=[0,1,5][index%3],entry=entry,solver=solver,
   rotation=rotation,limit=limit,power=[0,3][(index//5)%2],x=x,q=q)

def request(c):
 return ' '.join(str(c[k])for k in ['n','p','k','seed','prefix','entry','solver','rotation','limit','power'])+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in [c['x'],c['q']])

def source(c):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['prefix']);fits=[];warnings_seen=0
 model=FactorAnalysis(n_components=None if c['k']==-1 else c['k'],random_state=rng,
  svd_method=['lapack','randomized'][c['solver']],rotation=[None,'varimax','quartimax'][c['rotation']],
  max_iter=c['limit'],iterated_power=c['power'])
 for _ in range(2):
  with warnings.catch_warnings(record=True)as notes:
   warnings.simplefilter('always')
   if c['entry']==0:model.fit(c['x']);z=model.transform(c['x'])
   else:z=model.fit_transform(c['x'])
   query=model.transform(c['q'])
  warnings_seen+=len(notes);count=len(model.components_)
  fits.append(dict(meta=[model.n_iter_,int(not any(issubclass(v.category,ConvergenceWarning)for v in notes)),count],
   components=model.components_.tolist(),mean=model.mean_.tolist(),noise=model.noise_variance_.tolist(),history=list(model.loglike_),covariance=model.get_covariance().tolist(),train=z.tolist(),query=query.tolist()))
 normal=rng.normal(size=8);raw=rng.randint(0,2**32,size=8,dtype=np.uint32)
 return dict(fits=fits,normal=normal.tolist(),raw=raw.astype(np.uint64).tolist(),warnings=warnings_seen)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--cache',type=Path);args=ap.parse_args()
 assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3');root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),root/'src/sklearn_factor_analysis.f90',root/'src/sklearn_randomized_svd_core.f90',root/'src/sklearn_legacy_rng.f90',root/'app/reference_factor_state_driver.f90',args.executable,
  Path(sklearn.__file__).parent/'decomposition/_factor_analysis.py',Path(sklearn.__file__).parent/'utils/extmath.py',Path(np.random.mtrand.__file__),Path(np.random._mt19937.__file__)]
 frozen={str(p.resolve()):sha(p)for p in files};provenance=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,validator_sha256=sha(__file__),official_sha256={str(p):sha(p)for p in files[-4:]})
 cache={}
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
   meta=list(map(int,next(rows).split()));count=meta[2]
   fit=dict(meta=meta,components=np.fromstring(next(rows),sep=' ').reshape((count,c['p']),order='F').tolist(),mean=np.fromstring(next(rows),sep=' ').tolist(),noise=np.fromstring(next(rows),sep=' ').tolist(),history=np.fromstring(next(rows),sep=' ').tolist(),covariance=np.fromstring(next(rows),sep=' ').reshape((c['p'],c['p']),order='F').tolist(),train=np.fromstring(next(rows),sep=' ').reshape((c['n'],count),order='F').tolist(),query=np.fromstring(next(rows),sep=' ').reshape((3,count),order='F').tolist());native['fits'].append(fit)
   for field in ['meta','mean','noise','history','covariance']:
    a=np.asarray(fit[field]);b=np.asarray(target[field]);passed=np.array_equal(a,b)if field=='meta'else a.shape==b.shape and np.allclose(a,b,rtol=3e-6,atol=3e-6,equal_nan=True)
    if not passed:diff.append(dict(repeat=repeat,field=field));fields[field]+=1
   if count==target['meta'][2]and count:
    a=np.asarray(fit['components']);b=np.asarray(target['components']);cost=np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*abs(a@b.T);_,perm=linear_sum_assignment(cost);sign=np.where(np.sum(a*b[perm],axis=1)<0,-1.,1.)
    for field in ['components','train','query']:
     value=b[perm]*sign[:,None]if field=='components'else np.asarray(target[field])[:,perm]*sign
     if not np.allclose(fit[field],value,rtol=3e-6,atol=3e-6,equal_nan=True):diff.append(dict(repeat=repeat,field=field));fields[field]+=1
  native['normal']=np.fromstring(next(rows),sep=' ').tolist();native['raw']=list(map(int,next(rows).split()))
  if not np.allclose(native['normal'],want['normal'],atol=3e-15,rtol=3e-15):diff.append(dict(field='rng_normal'));fields['rng_normal']+=1
  if native['raw']!=want['raw']:diff.append(dict(field='rng_raw'));fields['rng_raw']+=1
  records.append(dict(config={k:v for k,v in c.items()if k not in ['x','q']},native=native,source=want,differences=diff))
 assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr);assert frozen=={p:sha(p)for p in frozen}
 failures=[i for i,r in enumerate(records)if r['differences']];args.report.write_text(json.dumps(dict(configurations=len(records),fits=len(records)*2,failures=failures,field_failures=dict(fields),records=records,inputs_sha256=frozen,provenance=provenance,input_sha256=hashlib.sha256(payload.encode()).hexdigest()),indent=2)+'\n');print('Factor state:',len(records),'configurations;',len(records)*2,'fits;',len(failures),'strict failures;',dict(fields));raise SystemExit(bool(failures))

if __name__=='__main__':main()
