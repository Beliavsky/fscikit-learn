"""Public DBSCAN/mean_shift functions against installed sklearn, dense and CSR."""
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
from pathlib import Path
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import dbscan,mean_shift
from sklearn.metrics import pairwise_distances
import sklearn.cluster._dbscan as db_source
import sklearn.cluster._mean_shift as ms_source

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__),Path(db_source.__file__),Path(ms_source.__file__)]}
 accepted=[];errors=[];warnings_count=0;cases=0;lines=[]
 def add(op,x,*,weights=None,seeds=None,**controls):
  nonlocal cases,warnings_count
  cases+=1;sparse=isinstance(x,csr_matrix);n,p=x.shape;nnz=x.nnz if sparse else 0
  data=[f'{op} {n} {p} {int(sparse)} {int(weights is not None)} {0 if seeds is None else len(seeds)} {nnz} {0 if seeds is None else seeds.shape[1]}']
  if op==1:
   c=dict(eps=.5,min_samples=5,metric='euclidean',algorithm='auto',leaf_size=30,p=2);c.update(controls)
   data += [f"{c['eps']} {c['min_samples']} {c['metric']} {c['algorithm']} {c['leaf_size']} {c['p']}"]
  else:
   c=dict(bandwidth=None,bin_seeding=False,min_bin_freq=1,cluster_all=True,max_iter=300);c.update(controls)
   data += [f"{int(c['bandwidth'] is not None)} {c['bandwidth'] or 0} {int(c['bin_seeding'])} {c['min_bin_freq']} {int(c['cluster_all'])} {c['max_iter']}"]
  if sparse:data += [' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(map(str,x.data))]
  else:data += [' '.join(map(str,row)) for row in x]
  if weights is not None:data += [' '.join(map(str,weights))]
  if seeds is not None:data += [' '.join(map(str,row)) for row in seeds]
  context=dict(case=cases,op=op,n=n,p=p,sparse=sparse,weighted=weights is not None,seeds=0 if seeds is None else len(seeds),controls=c)
  error=None
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:expected=dbscan(x.copy(),sample_weight=weights,**c) if op==1 else mean_shift(x.copy(),seeds=seeds,**c)
   except (ValueError,TypeError) as e:error=e
  warnings_count+=len(caught)
  if error is None:accepted.append((context,expected));lines.extend(data)
  else:errors.append((context,data,str(error)))
 for seed in [7,42,2026]:
  rng=np.random.default_rng(seed);x=rng.normal(0,.3,(24,3));x[12:]+=3;x[3]=x[2];x[0]=0
  w=rng.uniform(.2,2,len(x));w[:3]=[-3,0,5]
  for metric in ['euclidean','manhattan','chebyshev','minkowski']:
   for eps in [.2,1.,3.]:
    for weights in [None,w]:
     for data in [x,csr_matrix(x)]:add(1,data,metric=metric,eps=eps,min_samples=3,weights=weights,p=1.5 if metric=='minkowski' else 2)
  d=pairwise_distances(x)
  for weights in [None,w]:
   for data in [d,csr_matrix(d),csr_matrix(np.where(d<=1,d,0))]:add(1,data,metric='precomputed',eps=1.,min_samples=3,weights=weights)
  for algorithm in ['auto','brute','kd_tree','ball_tree']:
   add(1,x,algorithm=algorithm,eps=1,min_samples=2,leaf_size=3)
  x=np.r_[rng.normal(0,.04,(12,2)),rng.normal(3,.04,(12,2)),[[12.,12.]]]
  for bw in [None,.1,.5,2.]:
   for binning in [False,True]:
    for all_points in [False,True]:
     for limit in [0,10]:
      for seeds in [None,x[[0,12]]]:add(2,x,bandwidth=bw,bin_seeding=binning,cluster_all=all_points,max_iter=limit,seeds=seeds,min_bin_freq=2)
 for data in [np.zeros((1,2)),np.zeros((6,2))]:add(1,data,min_samples=1);add(2,data)
 x=np.arange(16,dtype=float).reshape(8,2)
 for controls in [dict(eps=0),dict(min_samples=0),dict(leaf_size=0),dict(algorithm='invalid'),dict(metric='invalid')]:add(1,x,**controls)
 for controls in [dict(bandwidth=-1),dict(bandwidth=0),dict(bandwidth=np.nan),dict(max_iter=-1),dict(min_bin_freq=0)]:add(2,x,**controls)
 add(2,x,seeds=np.zeros((1,3)));add(2,x,seeds=np.full((1,2),1e8),bandwidth=.1)
 payload='\n'.join(lines)+'\n';proc=subprocess.run([str(a.exe.resolve())],input=payload,capture_output=True,text=True,timeout=240)
 assert proc.returncode==0,(proc.stdout[-2500:],proc.stderr)
 rows=iter(proc.stdout.splitlines());values=0;maximum=0.;by_op={}
 for context,expected in accepted:
  if context['op']==1:
   count=int(next(rows));indices=np.fromstring(next(rows),sep=' ',dtype=int)-1;labels=np.fromstring(next(rows),sep=' ',dtype=int)
   assert count==len(indices)==len(expected[0]);np.testing.assert_array_equal(indices,expected[0],err_msg=str(context));np.testing.assert_array_equal(labels,expected[1],err_msg=str(context));values+=len(indices)+len(labels)
  else:
   nc,p=map(int,next(rows).split());centers=np.array([np.fromstring(next(rows),sep=' ') for _ in range(nc)]).reshape(nc,p);labels=np.fromstring(next(rows),sep=' ',dtype=int)
   np.testing.assert_allclose(centers,expected[0],rtol=3e-12,atol=3e-12,err_msg=str(context));np.testing.assert_array_equal(labels,expected[1],err_msg=str(context));maximum=max(maximum,float(np.max(np.abs(centers-expected[0]),initial=0)));values+=centers.size+labels.size
  by_op[context['op']]=by_op.get(context['op'],0)+1
 assert next(rows,None) is None
 for context,data,error in errors:
  p=subprocess.run([str(a.exe.resolve())],input='\n'.join(data)+'\n',capture_output=True,text=True,timeout=30)
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'Fortran runtime error' not in p.stderr,(context,error,p.stdout,p.stderr)
 assert all(sha(p)==v for p,v in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,scipy=scipy.__version__,cases=cases,accepted=len(accepted),source_rejections=len(errors),rejections=[dict(case=c['case'],op=c['op'],sparse=c['sparse'],source_error=e) for c,_,e in errors],values_checked=values,max_absolute_error=maximum,warning_count=warnings_count,accepted_by_operation=by_op,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs_sha256','rejections']}))
if __name__=='__main__':main()
