"""Raw sklearn 1.6.1 OPTICS estimator/graph metric and backend comparisons."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,importlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.cluster import OPTICS,compute_optics_graph
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

from optics_callable_reference import fixtures

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--reference-snapshot',type=Path);a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 sources={m.__file__:sha(m.__file__) for m in [importlib.import_module(n) for n in ['sklearn.cluster._optics','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.metrics._dist_metrics','scipy.spatial.distance','scipy.spatial._distance_wrap','scipy.spatial._distance_pybind','sklearn.neighbors._kd_tree','sklearn.neighbors._ball_tree','sklearn.metrics._pairwise_distances_reduction._argkmin','sklearn.metrics._pairwise_distances_reduction._radius_neighbors','numpy._core._multiarray_umath']]}
 reference=None
 if a.reference_snapshot:
  reference=json.loads(a.reference_snapshot.read_bytes())
  producer=a.reference_snapshot.with_name('reference_snapshot_producer.py')
  old_producer=next(p for p in reference['inputs'] if p.endswith('compare_optics_callables.py'))
  helper=Path(__file__).with_name('optics_callable_reference.py')
  assert sha(producer)==reference['inputs'][old_producer]
  assert sha(helper)==reference['inputs'][str(helper)]
  assert sources==reference['source_sha256']
 records=[];accepted=[];payloads=[];pending=[]
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2)
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  for case,kw,x,text in fixtures():
   record=dict(case=case,differences=[]);records.append(record)
   if len(records)%128==0:print('Prepared callable configurations',len(records),flush=True)
   if reference is not None:
    previous=reference['records'][len(records)-1]
    assert previous['case']==case
    if 'source_error' in previous:
     record['source_error']=previous['source_error']
     pending.append((record,pool.submit(subprocess.run,[str(a.executable)],input=text,text=True,capture_output=True)));continue
    record['source']=previous['source']
    accepted.append(record);payloads.append(text);continue
   try:
    model=OPTICS(cluster_method=case['method'],**kw).fit(x)
    graphkw=dict(kw,n_jobs=1)
    graph=compute_optics_graph(x,**graphkw)
   except (ValueError,TypeError) as error:
    record['source_error']=dict(type=type(error).__name__,message=str(error))
    pending.append((record,pool.submit(subprocess.run,[str(a.executable)],input=text,text=True,capture_output=True)))
    continue
   pred=lambda a:np.where(a<0,-1,a+1)
   record['source']=[model.ordering_+1,model.core_distances_,model.reachability_,pred(model.predecessor_),model.labels_,model.cluster_hierarchy_+1 if case['method']=='xi' else [],graph[0]+1,graph[1],graph[2],pred(graph[3])]
   record['source']=[np.asarray(v).ravel().tolist() for v in record['source']]
   accepted.append(record);payloads.append(text)
 for record,future in pending:
  run=future.result();output=run.stdout+run.stderr;record['native_returncode']=run.returncode
  if not run.returncode or 'fscikit-learn:' not in output or any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):record['differences'].append('rejection mismatch');record['native_output']=output
 pool.shutdown()
 payload=''.join(payloads)
 if reference is not None:
  assert len(records)==reference['configurations'] and hashlib.sha256(payload.encode()).hexdigest()==reference['input_sha256']
 run=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True)
 lines=run.stdout.splitlines()
 for i,record in enumerate(accepted):
  chunk=lines[10*i:10*i+10]
  if len(chunk)!=10:record['differences'].append('missing output');continue
  for j,(line,want) in enumerate(zip(chunk,record['source'])):
   got=np.fromstring(line,sep=' ')
   try:
    if j in [1,2,7,8]:np.testing.assert_allclose(got,want,rtol=3e-12,atol=3e-12,equal_nan=True)
    else:np.testing.assert_array_equal(got,want)
   except AssertionError:record['differences'].append(j);record.setdefault('native',{})[j]=got.tolist()
 a.report.parent.mkdir(parents=True,exist_ok=True)
 a.report.with_suffix('.stderr').write_text(run.stderr)
 assert all(sha(p)==h for p,h in sources.items())
 result=dict(source_sha256=sources,status='passed' if not run.returncode and not any(r['differences'] for r in records) else 'failed',configurations=len(records),accepted=len(accepted),matching_rejections=sum('source_error' in r and not r['differences'] for r in records),failed_configurations=sum(bool(r['differences']) for r in records),native_returncode=run.returncode,groups=10*len(accepted),sklearn=sklearn.__version__,scipy=scipy.__version__,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),inputs={str(Path(__file__)):sha(__file__),str(Path(__file__).with_name('optics_callable_reference.py')):sha(Path(__file__).with_name('optics_callable_reference.py')),str(a.executable):sha(a.executable)},records=records)
 if reference is not None:result['reference_snapshot_sha256']={str(a.reference_snapshot):sha(a.reference_snapshot),str(producer):sha(producer)}
 a.report.write_text(json.dumps(result,indent=2)+'\n')
 print({k:v for k,v in result.items() if k not in ['records','inputs','source_sha256']},flush=True)
 assert result['status']=='passed'

if __name__=='__main__':main()
