"""Shared RandomState KMeans/BisectingKMeans dense/CSR operations."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans,BisectingKMeans,k_means
from compare_bisecting_kmeans import tree_arrays
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['metadata','labels','centers','inertia','predict','transform','scores','fit_predict','fit_transform','tree_centers','children','tree_labels','tree_counts','tree_scores','state_normal','state_raw']

def fixtures():
 for kind in [0,1]:
  for method,strategy,algorithm,layout,weighted,runs,seed,prime in itertools.product(range(3 if kind==0 else 2),range(1 if kind==0 else 2),range(2),range(4),range(2),[1,3],[7,4294967295],range(2)):
   index=fixtures.count;fixtures.count+=1
   n,p,k=[(31,2,1),(37,3,3),(29,5,5)][index%3]
   yield dict(kind=kind,method=method,strategy=strategy,algorithm=algorithm,layout=layout,weighted=weighted,runs=runs,seed=seed,prime=prime,n=n,p=p,k=k,limit=1 if index%2 else 6)
fixtures.count=0

def arrays(c):
 r=np.random.RandomState((991+c['seed'])%2**32);x=r.normal(size=(c['n'],c['p']))+np.arange(c['n'])[:,None]%3*3
 x[np.abs(x)<.35]=0;q=r.normal(size=(5,c['p']))+.5
 w=np.ones(c['n'])if c['weighted']==0 else np.linspace(.2,2,c['n'])
 if c['weighted']:w[::7]=0
 return x,q,w,np.linspace(.5,1.5,5)

def storage(c,stage):
 return 0 if c['layout']==0 else 1 if c['layout']==1 else (stage-1)%2 if c['layout']==2 else stage%2

def suffix(r):
 copy=np.random.RandomState();copy.set_state(r.get_state())
 return copy.normal(size=5),copy.randint(0,2**32,size=630,dtype=np.uint32)

def request(c):
 header=[c[k]for k in ['kind','algorithm','method','strategy','layout','runs','limit','prime','seed','n','p','k']]
 return ' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))

def source(c):
 x,q,w,qw=arrays(c);r=np.random.RandomState(c['seed'])
 if c['prime']:r.normal()
 init=x[:c['k']].copy()if c['method']==2 else 'random'if c['method']==1 else'k-means++'
 options=dict(n_clusters=c['k'],n_init=c['runs'],max_iter=c['limit'],tol=1e-4,algorithm=['lloyd','elkan'][c['algorithm']],init=init,random_state=r)
 model=KMeans(**options)if c['kind']==0 else BisectingKMeans(**options,bisecting_strategy=['biggest_inertia','largest_cluster'][c['strategy']])
 stages=[]
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  for stage,scale in enumerate([1.,1.25,.8,1.1],1):
   sparse=storage(c,stage);data=csr_matrix(x*scale)if sparse else x*scale
   query=csr_matrix(q)if (stage+c['layout'])%2 else q
   extra_predict=[];extra_transform=[]
   if c['kind']==0 and stage==4:
    replay=np.random.RandomState();replay.set_state(r.get_state())
    centers,labels,inertia,it=k_means(data,**options,sample_weight=w,return_n_iter=True)
    model=KMeans(**dict(options,random_state=replay));model.fit(data,sample_weight=w)
    np.testing.assert_array_equal(centers,model.cluster_centers_);np.testing.assert_array_equal(labels,model.labels_)
    assert inertia==model.inertia_ and it==model.n_iter_
    for a,b in zip(suffix(r),suffix(replay)):np.testing.assert_array_equal(a,b)
   elif stage==2:extra_predict=model.fit_predict(data,sample_weight=w).tolist()
   elif stage==3:extra_transform=model.fit_transform(data,sample_weight=w).ravel(order='F').tolist()
   else:model.fit(data,sample_weight=w)
   metadata=[model.n_features_in_,model.n_iter_,model._n_init]if c['kind']==0 else[model.n_features_in_,2*c['k']-1]
   row=dict(metadata=metadata,labels=model.labels_.tolist(),centers=model.cluster_centers_.ravel(order='F').tolist(),inertia=[model.inertia_],predict=model.predict(query).tolist(),transform=model.transform(query).ravel(order='F').tolist(),scores=[model.score(query,sample_weight=qw),model.score(data,sample_weight=w)],fit_predict=extra_predict,fit_transform=extra_transform)
   trees=tree_arrays(model,sparse_fit=bool(sparse))if c['kind']else{}
   for key in ['tree_centers','children','tree_labels','tree_counts','tree_scores']:row[key]=np.asarray(trees[key]).ravel(order='F').tolist()if key in trees else[]
   row['state_normal'],row['state_raw']=[a.tolist()for a in suffix(r)];stages.append(row)
 return stages,len(notes)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 fixtures.count=0;cases=list(fixtures());requests=[request(c)for c in cases];expected=[];warns=0
 for i,c in enumerate(cases):
  value,count=source(c);expected.append(value);warns+=count
  if(i+1)%200==0:print('Source KMeans state',i+1,flush=True)
 records=[];output_hash=hashlib.sha256();state_checks=0
 for start in range(0,len(cases),8):
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8')as output:
   p=subprocess.run([args.executable],input=''.join(requests[start:start+8]),text=True,stdout=output,stderr=subprocess.PIPE);output.seek(0);text=output.read()
  assert p.returncode==0,(start,p.stderr,text[-1500:]);output_hash.update(text.encode());rows=iter(text.splitlines())
  for i in range(start,min(start+8,len(cases))):
   actual=[];diff=[]
   for stage,want in enumerate(expected[i]):
    row={k:np.fromstring(next(rows),sep=' ').tolist()for k in FIELDS};actual.append(row)
    for key in FIELDS:
     a,b=row[key],want[key];state_checks+=key.startswith('state_')
     exact=key in ['metadata','labels','predict','fit_predict','children','tree_labels','tree_counts','state_normal','state_raw']
     equal=a==b if exact else len(a)==len(b)and np.allclose(a,b,atol=3e-8,rtol=3e-8)
     if not equal:diff.append(dict(stage=stage,field=key))
   records.append(dict(case=cases[i],native=actual,source=expected[i],differences=diff))
  assert next(rows,None)is None
 failures=[i for i,r in enumerate(records)if r['differences']]
 report=dict(cases=len(cases),fits=4*len(cases),state_checks=state_checks,failures=failures,records=records,source_warnings=warns,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
 args.report.write_text(json.dumps(report,indent=2)+'\n');print('KMeans state:',len(cases),'cases;',len(failures),'strict cases;',sum(d['field'].startswith('state_')for r in records for d in r['differences']),'state fields');return bool(failures)
if __name__=='__main__':raise SystemExit(main())
