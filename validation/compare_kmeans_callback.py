"""Callable KMeans initializers: working inputs, restarts, wrappers and streams."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.cluster import KMeans,k_means
FIELDS=['metadata','centers','labels','inertia','trace','predict','transform','score','fit_predict','fit_transform','state_normal','state_raw']
EXACT={'metadata','labels','predict','fit_predict','state_normal','state_raw'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for values in itertools.product(range(3),range(3),range(3),range(2),[0,1,3],[1,8],[7,4294967295],range(2)):
  yield dict(zip(['kind','layout','route','algorithm','runs','limit','seed','prime'],values))

def arrays(c):
 r=np.random.RandomState((991+c['seed'])%2**32);x=r.normal(size=(31,3))+np.arange(31)[:,None]%3*3
 x[np.abs(x)<.35]=0;w=np.linspace(.2,2,31) if c['prime'] else np.ones(31)
 if c['prime']:w[::7]=0
 return x,r.normal(size=(5,3))+.5,w,np.linspace(.5,1.5,5)

def request(c):
 return ' '.join(str(c[k]) for k in ['kind','layout','route','algorithm','runs','limit','seed','prime'])+'\n'+''.join(
  ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in arrays(c))

def initializer(kind,trace):
 def initialize(x,n_clusters,random_state):
  x=x.toarray() if issparse(x) else x
  if kind==0:ids=np.arange(n_clusters)*7%len(x)
  elif kind==1:ids=random_state.randint(0,len(x),size=n_clusters,dtype=np.int32)
  else:ids=(random_state.uniform(size=n_clusters)*len(x)).astype(int)
  centers=x[ids].copy()
  if kind==0:centers+=.125*(np.arange(n_clusters)[:,None]+np.arange(x.shape[1])[None,:]+2)
  else:centers+=.05*random_state.normal(size=centers.shape)
  trace.append(np.r_[x.sum(axis=0),x[0],centers.ravel(order='F')])
  return centers
 return initialize

def suffix(r):
 copy=np.random.RandomState();copy.set_state(r.get_state())
 return copy.normal(size=5),copy.randint(0,2**32,size=630,dtype=np.uint32)

def source_guards():
 records=[]
 for sparse,bad in itertools.product([False,True],['shape','nonfinite']):
  def invalid(x,n_clusters,random_state):
   x=x.toarray() if issparse(x) else x
   centers=x[:n_clusters].copy()
   if bad=='shape':return centers[:-1]
   centers[0,0]=np.nan;return centers
  x=np.arange(30,dtype=float).reshape(10,3)
  try:KMeans(n_clusters=3,n_init=1,init=invalid,random_state=7).fit(csr_matrix(x) if sparse else x)
  except ValueError:records.append(dict(sparse=sparse,invalid=bad,rejected=True))
  else:raise AssertionError(('Source accepted invalid initializer',sparse,bad))
 return records

def source(c):
 x,q,w,qw=arrays(c);r=np.random.RandomState(c['seed'])
 if c['prime']:r.normal()
 trace=[];init=initializer(c['kind'],trace)
 options=dict(n_clusters=3,n_init='auto' if c['runs']==0 else c['runs'],max_iter=c['limit'],
  algorithm=['lloyd','elkan'][c['algorithm']],random_state=r,init=init)
 model=KMeans(**options);records=[]
 with warnings.catch_warnings(record=True) as notes:
  warnings.simplefilter('always')
  for stage in range(1,5):
   trace.clear();data=x*(1+.1*(stage-1));ep=[];et=[]
   if c['layout']==1 or c['layout']==2 and stage%2==0:data=csr_matrix(data)
   functional=c['route']==1 or c['route']==2 and stage%2==0
   if functional:
    replay=np.random.RandomState();replay.set_state(r.get_state())
    centers,labels,inertia,n_iter=k_means(data,sample_weight=w,return_n_iter=True,**options)
    witness=[];model=KMeans(**dict(options,random_state=replay,init=initializer(c['kind'],witness)))
    model.fit(data,sample_weight=w)
    np.testing.assert_array_equal(centers,model.cluster_centers_);np.testing.assert_array_equal(labels,model.labels_)
    assert inertia==model.inertia_ and n_iter==model.n_iter_
    for a,b in zip(suffix(r),suffix(replay)):np.testing.assert_array_equal(a,b)
   elif stage==2:ep=model.fit_predict(data,sample_weight=w).tolist()
   elif stage==3:et=model.fit_transform(data,sample_weight=w).ravel(order='F').tolist()
   else:model.fit(data,sample_weight=w)
   # A witness uses a copied generator; subsequent real estimator fits must
   # return to the original callable and mutable constructor stream.
   model.set_params(init=init,random_state=r)
   query=csr_matrix(q) if stage%2==0 else q
   row=dict(metadata=[model.n_features_in_,model.n_iter_,model._n_init,len(trace)],
    centers=model.cluster_centers_.ravel(order='F').tolist(),labels=model.labels_.tolist(),inertia=[model.inertia_],
    trace=np.array(trace).ravel(order='F').tolist(),predict=model.predict(query).tolist(),
    transform=model.transform(query).ravel(order='F').tolist(),score=[model.score(query,sample_weight=qw)],
    fit_predict=ep,fit_transform=et)
   row['state_normal'],row['state_raw']=[a.tolist() for a in suffix(r)];records.append(row)
 return records,len(notes)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
 args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 guards=source_guards();cases=list(fixtures());requests=[request(c) for c in cases];expected=[];warns=0
 for i,c in enumerate(cases):
  value,count=source(c);expected.append(value);warns+=count
  if (i+1)%200==0:print('Source callable KMeans',i+1,flush=True)
 records=[];output_hash=hashlib.sha256();state_checks=0
 for start in range(0,len(cases),8):
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as output:
   proc=subprocess.run([args.executable],input=''.join(requests[start:start+8]),text=True,stdout=output,stderr=subprocess.PIPE)
   output.seek(0);text=output.read()
  assert proc.returncode==0,(start,proc.stderr,text[-1500:]);output_hash.update(text.encode());rows=iter(text.splitlines())
  for i in range(start,min(start+8,len(cases))):
   actual=[];diff=[]
   for stage,want in enumerate(expected[i],1):
    row={k:np.fromstring(next(rows),sep=' ').tolist() for k in FIELDS};actual.append(row)
    for key in FIELDS:
     a,b=row[key],want[key];state_checks+=key.startswith('state_')
     equal=a==b if key in EXACT else len(a)==len(b) and np.allclose(a,b,atol=3e-8,rtol=3e-8)
     if not equal:diff.append(dict(stage=stage,field=key))
   records.append(dict(case=cases[i],native=actual,source=expected[i],differences=diff))
  assert next(rows,None) is None
 failures=[i for i,r in enumerate(records) if r['differences']]
 report=dict(cases=len(cases),fits=4*len(cases),state_checks=state_checks,failures=failures,records=records,source_guards=guards,
  callback_calls=sum(row['metadata'][3] for case in expected for row in case),source_warnings=warns,
  input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),
  executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n')
 print('Callable KMeans:',len(cases),'cases;',len(failures),'strict cases;',sum(d['field'].startswith('state_') for r in records for d in r['differences']),'state fields',flush=True)
 return bool(failures)

if __name__=='__main__':raise SystemExit(main())
