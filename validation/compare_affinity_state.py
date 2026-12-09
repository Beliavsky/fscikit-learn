"""AffinityPropagation dense/CSR/functional fits sharing one RandomState."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.cluster import AffinityPropagation,affinity_propagation
FIELDS=['metadata','indices','labels','affinity','predict','centers','state_normal','state_raw']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for values in itertools.product(range(5),range(6),range(4),range(2),[7,4294967295],range(2)):
  yield dict(zip(['kind','mode','pref','control','seed','prime'],values))

def arrays(c):
 r=np.random.RandomState((991+c['seed'])%2**32);n=[9,7,8,1,5][c['kind']]
 x=r.normal(size=(n,3))+np.arange(n)[:,None]%3*3;x[np.abs(x)<.35]=0
 if c['kind']==1:x[:]=2
 if c['kind']==2:x[:]=np.arange(n)[:,None]%2
 if c['kind']==3:x[:]=1
 if c['kind']==4:x[:]=0
 q=r.normal(size=(3,3));s=-np.sum((x[:,None]-x[None,:])**2,axis=2)
 if c['kind']==2:s+=r.normal(scale=.001,size=(n,n))
 return x,q,s,np.linspace(-.1,.2,n) if c['kind']==4 else np.linspace(-12,1,n)

def request(c):
 x,q,s,p=arrays(c)
 return ' '.join(map(str,[c['mode'],len(x),x.shape[1],c['pref'],c['control'],c['seed'],c['prime']]))+'\n'+''.join(
  ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,q,s,p])

def source(c):
 x,q,s,p=arrays(c);r=np.random.RandomState(c['seed'])
 if c['prime']:r.normal()
 options=dict(preference=[None,-5.,1.,p][c['pref']],damping=.8 if c['control'] else .5,
  max_iter=1 if c['control'] else 80,convergence_iter=15 if c['control'] else 5,random_state=r)
 model=AffinityPropagation(affinity='precomputed' if c['mode']>=3 else 'euclidean',**options)
 records=[]
 with warnings.catch_warnings(record=True) as notes:
  warnings.simplefilter('always')
  for stage in range(1,5):
   functional=c['mode']==4 or c['mode']==5 and stage%2==0
   if functional:
    indices,labels,n_iter=affinity_propagation(s.copy(),return_n_iter=True,**options)
    row=dict(metadata=[n_iter,len(indices)],indices=(np.asarray(indices)+1).tolist(),labels=labels.tolist(),affinity=[],predict=[],centers=[])
   else:
    data=s.copy() if c['mode']>=3 else csr_matrix(x) if c['mode']==1 or c['mode']==2 and stage%2==0 else x.copy()
    if stage%2==0:model.fit_predict(data)
    else:model.fit(data)
    row=dict(metadata=[model.n_iter_,len(model.cluster_centers_indices_)],indices=(np.asarray(model.cluster_centers_indices_)+1).tolist(),
     labels=model.labels_.tolist(),affinity=model.affinity_matrix_.ravel(order='F').tolist(),predict=[],centers=[])
    if c['mode']<3:
     row['predict']=model.predict(csr_matrix(q) if stage%2==0 else q).tolist()
     centers=model.cluster_centers_;centers=centers.toarray() if issparse(centers) else centers
     row['centers']=centers.ravel(order='F').tolist()
   copy=np.random.RandomState();copy.set_state(r.get_state())
   row['state_normal']=copy.normal(size=5).tolist();row['state_raw']=copy.randint(0,2**32,size=630,dtype=np.uint32).tolist()
   records.append(row)
 return records,len(notes)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
 args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 cases=list(fixtures());requests=[request(c) for c in cases];expected=[];warns=0
 for i,c in enumerate(cases):
  value,count=source(c);expected.append(value);warns+=count
  if (i+1)%200==0:print('Source affinity state',i+1,flush=True)
 records=[];output_hash=hashlib.sha256();state_checks=0;tiny_values=0;tiny_nonzero=0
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
     equal=len(a)==len(b) and np.allclose(a,b,rtol=5e-13,atol=5e-13) if key=='affinity' else a==b
     if not equal:diff.append(dict(stage=stage,field=key))
     if key=='affinity' and a and cases[i]['kind']==4:
      n=5;mask=~np.eye(n,dtype=bool);av=np.array(a).reshape(n,n,order='F')[mask];bv=np.array(b).reshape(n,n,order='F')[mask]
      tiny_values+=len(av);tiny_nonzero+=int(np.count_nonzero(bv))
      if not np.allclose(av,bv,rtol=3e-15,atol=0):diff.append(dict(stage=stage,field='tiny_noise'))
   records.append(dict(case=cases[i],native=actual,source=expected[i],differences=diff))
  assert next(rows,None) is None
 failures=[i for i,r in enumerate(records) if r['differences']]
 report=dict(cases=len(cases),fits=4*len(cases),state_checks=state_checks,tiny_values=tiny_values,tiny_nonzero=tiny_nonzero,failures=failures,records=records,
  source_warnings=warns,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),
  executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n')
 print('Affinity state:',len(cases),'cases;',len(failures),'strict cases;',sum(d['field'].startswith('state_') for r in records for d in r['differences']),'state fields',flush=True)
 return bool(failures)

if __name__=='__main__':raise SystemExit(main())
