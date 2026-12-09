"""CSR feature HDBSCAN, with explicitly identified sklearn CSR-center corrections."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from scipy.cluster.hierarchy import cophenet
from sklearn.cluster import HDBSCAN
from sklearn.cluster._hdbscan import _tree
from sklearn.cluster._hdbscan.hdbscan import _get_finite_row_indices
from sklearn.metrics import pairwise_distances,adjusted_rand_score
from compare_hdbscan import hierarchy,finite_hierarchy,linkage_array
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for seed,n,p in [(0,37,3),(7,49,7),(42,33,129)]:
  r=np.random.RandomState(281+seed);base=r.normal(size=(n,p))*.15
  base+=np.repeat(np.array([-3.,0.,4.]),[n//3,n//3,n-2*(n//3)])[:,None]
  base[r.random_sample(base.shape)<.25]=0
  for case,style,operation in itertools.product(range(17),range(4),[1,2]):
   x=base.copy();c=dict(seed=seed,case=case,style=style,operation=operation,n=n,p=p,
    metric='euclidean',method='eom',min_cluster_size=4,min_samples=3,max_cluster_size=0,alpha=1.,epsilon=0.,allow=False,centers='none')
   if case in [1,2,3,4,5]:c['metric']=['manhattan','cosine','l1','l2','cityblock'][case-1]
   if case==6:c['method']='leaf'
   if case==7:c.update(alpha=.6,epsilon=.2)
   if case==8:c['allow']=True;x=r.normal(size=(n,p))
   if case==9:c['min_samples']=1;x[1]=x[0];x[3]=0
   if case==10:c.update(min_cluster_size=n+3,centers='both')
   if case in [11,12,13]:c['centers']=['centroid','medoid','both'][case-11]
   if case in [14,15]:
    x[1,0]=np.nan;x[4,1]=np.inf;x[7,0]=np.inf;x[7,1]=-np.inf
   if case==15:c['centers']='both'
   if case==16:c.update(metric='cosine',method='leaf',alpha=1.3)
   c['x']=x;yield c
 # Separate invalid-input fixtures retain the complete valid grid above.
 base=dict(seed=0,style=0,operation=1,n=12,p=3,metric='euclidean',method='eom',min_cluster_size=3,min_samples=3,max_cluster_size=0,alpha=1.,epsilon=0.,allow=False,centers='none')
 for index,kind in enumerate(['minkowski','chebyshev','sqeuclidean','unknown','one_row','empty_rows','empty_columns','few_finite','min_samples','alpha']):
  c=dict(base,case=100+index);x=np.arange(36.,dtype=float).reshape((12,3))*.1
  if index<4:c['metric']=kind
  elif kind=='one_row':x=x[:1];c['min_samples']=1
  elif kind=='empty_rows':x=x[:0];c['min_samples']=1
  elif kind=='empty_columns':x=x[:,:0]
  elif kind=='few_finite':x[1:]=np.nan
  elif kind=='min_samples':c['min_samples']=13
  else:c['alpha']=0
  c['n'],c['p']=x.shape;c['x']=x;yield c

def matrix(c):
 a=csr_matrix(c['x']);style=c['style']
 if style==0:return a
 ptr=[0];columns=[];values=[]
 for i in range(a.shape[0]):
  cols=a.indices[a.indptr[i]:a.indptr[i+1]];vals=a.data[a.indptr[i]:a.indptr[i+1]]
  for col,val in zip(cols[::-1],vals[::-1]):
   if style==2:columns.extend([int(col),int(col)]);values.extend([val*.5,val*.5])
   else:columns.append(int(col));values.append(val)
  if style==3:columns.extend([0,0,1]);values.extend([.07,-.07,0.])
  ptr.append(len(columns))
 return csr_matrix((np.array(values),np.array(columns,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=a.shape)

def options(c,centers=False):
 return dict(min_cluster_size=c['min_cluster_size'],min_samples=c['min_samples'],max_cluster_size=None if c['max_cluster_size']==0 else c['max_cluster_size'],alpha=c['alpha'],cluster_selection_epsilon=c['epsilon'],allow_single_cluster=c['allow'],cluster_selection_method=c['method'],metric=c['metric'],algorithm='brute',copy=True,store_centers=None if not centers or c['centers']=='none'else c['centers'])

def center_formula(a,labels,probabilities,mode):
 result={};count=max(0,int(np.max(labels))+1);centroids=[];medoids=[]
 with np.errstate(all='ignore'):
  for k in range(count):
   rows=np.flatnonzero(labels==k);group=a[rows];strength=probabilities[rows]
   if mode in ['centroid','both']:centroids.append(np.average(group.toarray(),weights=strength,axis=0))
   if mode in ['medoid','both']:
    d=pairwise_distances(group,metric=center_formula.metric);cost=np.sum(d*strength,axis=1);medoids.append(group[int(np.argmin(cost))].toarray()[0])
 if mode in ['centroid','both']:result['centroids']=np.asarray(centroids).reshape((count,a.shape[1])).ravel(order='F').tolist()
 if mode in ['medoid','both']:result['medoids']=np.asarray(medoids).reshape((count,a.shape[1])).ravel(order='F').tolist()
 return result

def oracle(c,a):
 data=a.copy();original=data.copy();notes=[]
 with warnings.catch_warnings(record=True)as notes:
  warnings.simplefilter('always')
  try:model=HDBSCAN(**options(c)).fit(data)
  except (ValueError,TypeError)as e:return dict(error=dict(kind=type(e).__name__,message=str(e)))
 tree=model._single_linkage_tree_;finite=_get_finite_row_indices(data.copy());nf=len(finite)
 d=pairwise_distances(data[finite],metric=c['metric'])/c['alpha'];core=np.partition(d,c['min_samples']-1,axis=1)[:,c['min_samples']-1]
 expected=dict(labels=model.labels_.tolist(),probabilities=model.probabilities_.tolist(),finite=(finite+1).tolist(),core=core.tolist(),meta=[a.shape[1],max(0,int(model.labels_.max())+1),int(np.isinf(tree['value'][:nf-1]).any())],distances=tree['value'].tolist())
 correction=None
 if c['centers']!='none':
  try:
   with warnings.catch_warnings():warnings.simplefilter('ignore');stored=HDBSCAN(**options(c,True)).fit(original.copy())
  except (ValueError,TypeError,IndexError)as e:correction=dict(kind=type(e).__name__,message=str(e),scope='CSR center storage')
  center_formula.metric=c['metric'];expected.update(center_formula(original,model.labels_,model.probabilities_,c['centers']))
 return dict(expected=expected,tree=tree,finite=finite,correction=correction,warnings=len(notes))

def payload(c,a):
 lines=[f"{c['n']} {c['p']} 2 3 {c['operation']}",f"{c['min_cluster_size']} {c['min_samples']} {c['max_cluster_size']} {c['alpha']} {c['epsilon']} 2 {'T'if c['allow']else'F'}",f"{c['metric']} {c['method']} {c['centers']}",'0',str(a.nnz)]
 for v in [a.indptr+1,a.indices+1,a.data]:lines.append(' '.join(format(x,'.17g')for x in v))
 return '\n'.join(lines+['.2 1.0'])+'\n'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
 source_root=Path(sklearn.__file__).parent
 source_files=['cluster/_hdbscan/hdbscan.py','cluster/_hdbscan/_reachability.pyx','cluster/_hdbscan/_linkage.pyx','cluster/_hdbscan/_tree.pyx']
 source_hashes={name:sha(source_root/name)for name in source_files}
 cases=list(fixtures());records=[];input_hash=hashlib.sha256();output_hash=hashlib.sha256()
 with tempfile.TemporaryDirectory(prefix='fsklearn-hdbscan-csr-reference-')as name:
  work=Path(name).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve()and work.name.startswith('fsklearn-hdbscan-csr-reference-')
  for index,c in enumerate(cases):
   a=matrix(c);want=oracle(c,a);text=payload(c,a);input_hash.update(text.encode());(work/'case.in').write_text(text)
   p=subprocess.run([args.executable,work/'case.in',work/'case.out','csr'],text=True,capture_output=True);actual={};diff=[]
   if 'error'in want:
    assert 'SIGFPE'not in p.stderr and 'Fortran runtime error'not in p.stderr,(c,p.stdout,p.stderr)
    assert p.returncode!=0 and 'fscikit-learn:'in p.stdout,(c,p.stdout,p.stderr)
   else:
    assert p.returncode==0,(c,p.stdout,p.stderr)
    raw=(work/'case.out').read_text();output_hash.update(raw.encode())
    actual={line.split()[0]:np.array([float(x)for x in line.split()[1:]])for line in raw.splitlines()}
    assert actual['input_preserved'].tolist()==[1]
    for key,value in want['expected'].items():
     v=np.asarray(value);same=np.array_equal(actual[key],v,equal_nan=True)if key in ['labels','finite','meta']else np.allclose(actual[key],v,atol=3e-8,rtol=3e-8,equal_nan=True)
     if not same:diff.append(key)
    if c['operation']==2:assert np.array_equal(actual['fit_predict'],actual['labels'])
    tree=hierarchy(actual['children'].reshape((-1,2),order='F').astype(int)-1,actual['distances'],actual['sizes'].astype(int))
    left=finite_hierarchy(tree,want['finite'],c['n']);right=finite_hierarchy(want['tree'],want['finite'],c['n'])
    if not np.allclose(cophenet(linkage_array(left)),cophenet(linkage_array(right)),atol=3e-8,rtol=3e-8,equal_nan=True):diff.append('cophenetic')
    if c['centers']!='none':
     center_formula.metric=c['metric'];independent=center_formula(a,actual['labels'].astype(int),actual['probabilities'],c['centers'])
     for key,value in independent.items():assert np.allclose(actual[key],value,atol=3e-8,rtol=3e-8,equal_nan=True),(c,key,'independent native center formula')
   row=dict(case={k:v for k,v in c.items()if k!='x'},differences=diff,source_error=want.get('error'),source_center_correction=want.get('correction'),native={k:v.tolist()for k,v in actual.items()},source=want.get('expected'))
   if actual:row['partition_equal']=adjusted_rand_score(actual['labels'],want['expected']['labels'])==1 and np.array_equal(actual['labels']<0,np.asarray(want['expected']['labels'])<0)
   records.append(row)
   if(index+1)%100==0:print('CSR HDBSCAN features',index+1,flush=True)
 failures=[i for i,r in enumerate(records)if r['differences']];corrections=[i for i,r in enumerate(records)if r['source_center_correction']]
 assert source_hashes=={name:sha(source_root/name)for name in source_files}
 result=dict(cases=len(cases),matching_rejections=sum(r['source_error']is not None for r in records),source_sha256=source_hashes,failures=failures,source_center_corrections=corrections,records=records,input_sha256=input_hash.hexdigest(),native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__),sklearn=sklearn.__version__)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('CSR feature HDBSCAN:',len(cases),'cases;',len(failures),'strict failures;',len(corrections),'documented center corrections',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
