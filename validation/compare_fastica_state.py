"""FastICA mutable RandomState, repeated fits and Gaussian-cache consumption."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from sklearn.decomposition import FastICA,fastica

def fixtures():
 for index,(shape,seed,solver,algorithm,whiten,entry,initial,limit)in enumerate(itertools.product(
  [(19,2),(31,3)],[0,7,4294967295],range(2),range(2),range(3),range(3),range(2),[1,25])):
  n,p=shape;data=np.random.RandomState(619+n+p);signal=data.laplace(size=(n,p));signal[:,1]=data.uniform(-2,2,n)
  x=signal@data.normal(size=(p,p))+np.arange(p);k=[0,1,p,p+2][(index//7)%4];count=p if whiten==2 else min(n,p,k or p)
  w=np.eye(count)+np.arange(count*count).reshape(count,count)*.03 if initial else None
  yield dict(index=index,n=n,p=p,k=k,seed=seed,prefix=[0,1,5][index%3],entry=entry,solver=solver,
   algorithm=algorithm,whiten=whiten,initial=initial,repeats=3,limit=limit,fun=(index//5)%4,compute=(index//3)%2,x=x,w=w)

def request(c):
 text=' '.join(str(c[k])for k in ['n','p','k','seed','prefix','entry','solver','algorithm','whiten','initial','repeats','limit','fun','compute'])+'\n'
 for a in [c['x'],c['w']]:
  if a is not None:text+=' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'
 return text

def source(c):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['prefix']);fits=[]
 def cube(x):return x**3,np.mean(3*x**2,axis=-1)
 kw=dict(n_components=c['k']or None,random_state=rng,whiten_solver=['svd','eigh'][c['solver']],
  algorithm=['parallel','deflation'][c['algorithm']],whiten=['unit-variance','arbitrary-variance',False][c['whiten']],
  fun=['logcosh','exp','cube',cube][c['fun']],w_init=c['w'],max_iter=c['limit'])
 model=FastICA(**kw)
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  for _ in range(c['repeats']):
   if c['entry']==2:K,W,S,mean,it=fastica(c['x'],**kw,compute_sources=bool(c['compute']),return_X_mean=True,return_n_iter=True)
   else:
    if c['entry']==0:model.fit(c['x']);S=model.transform(c['x'])
    else:S=model.fit_transform(c['x'])
    K=getattr(model,'whitening_',None);W=model._unmixing;mean=getattr(model,'mean_',None);it=model.n_iter_
   fits.append(dict(meta=[it,int(K is not None),int(mean is not None),int(S is not None)],
    whitening=[]if K is None else K.ravel(order='F').tolist(),unmixing=W.ravel(order='F').tolist(),
    sources=[]if S is None else S.ravel(order='F').tolist(),mean=[]if mean is None else mean.tolist()))
 normal=rng.normal(size=8);raw=rng.randint(0,2**32,size=8,dtype=np.uint32)
 return dict(fits=fits,normal=normal.tolist(),raw=raw.astype(np.uint64).tolist(),warnings=len(notes))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
 ap.add_argument('--cache',type=Path);args=ap.parse_args();assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 files=[Path(__file__),root/'src/sklearn_fast_ica.f90',root/'src/sklearn_legacy_rng.f90',root/'app/reference_fastica_state_driver.f90',args.executable,
  Path(sklearn.__file__).parent/'decomposition/_fastica.py',Path(sklearn.__file__).parent/'utils/validation.py',
  Path(np.random.mtrand.__file__),Path(np.random._mt19937.__file__)]
 frozen={str(p.resolve()):sha(p)for p in files};cases=list(fixtures());payload=''.join(request(c)for c in cases)
 provenance=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,validator_sha256=sha(__file__),
  official_sha256={str(p):sha(p)for p in files[-4:]})
 cache={}
 if args.cache and args.cache.exists():
  saved=json.loads(args.cache.read_text());assert saved['provenance']==provenance;cache=saved['cases']
 expected=[]
 for c in cases:
  key=hashlib.sha256(request(c).encode()).hexdigest()
  if key not in cache:cache[key]=source(c)
  expected.append(cache[key])
 if args.cache:args.cache.write_text(json.dumps(dict(provenance=provenance,cases=cache),separators=(',',':'))+'\n')
 proc=subprocess.run([str(args.executable)],input=payload,text=True,capture_output=True);rows=iter(proc.stdout.splitlines());records=[];fields={}
 for number,(c,want)in enumerate(zip(cases,expected),1):
  header=next(rows,None)
  if header!=f'CASE {number}':raise AssertionError((number,header,proc.returncode,proc.stderr[-3000:]))
  native=dict(fits=[]);differences=[]
  for repeat,target in enumerate(want['fits']):
   fit={field:np.fromstring(next(rows),sep=' ').tolist()for field in ['meta','whitening','unmixing','sources','mean']};native['fits'].append(fit)
   for field in fit:
    a=np.asarray(fit[field]);b=np.asarray(target[field]);passed=np.array_equal(a,b)if field=='meta'else a.shape==b.shape and np.allclose(a,b,atol=3e-8,rtol=3e-8,equal_nan=True)
    if not passed:differences.append(dict(repeat=repeat,field=field));fields[field]=fields.get(field,0)+1
  native['normal']=np.fromstring(next(rows),sep=' ').tolist();native['raw']=list(map(int,next(rows).split()))
  if not np.allclose(native['normal'],want['normal'],atol=3e-15,rtol=3e-15):differences.append(dict(field='rng_normal'));fields['rng_normal']=fields.get('rng_normal',0)+1
  if native['raw']!=want['raw']:differences.append(dict(field='rng_raw'));fields['rng_raw']=fields.get('rng_raw',0)+1
  records.append(dict(config={k:v for k,v in c.items()if k not in ['x','w']},native=native,source=want,differences=differences))
 assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr)
 assert frozen=={p:sha(p)for p in frozen};failures=[i for i,r in enumerate(records)if r['differences']]
 report=dict(configurations=len(records),fits=sum(len(r['native']['fits'])for r in records),failures=failures,field_failures=fields,records=records,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),provenance=provenance,returncode=proc.returncode)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print('Mutable FastICA:',len(records),'configurations;',report['fits'],'fits;',len(failures),'strict failures;',fields)
 raise SystemExit(bool(failures))

if __name__=='__main__':main()
