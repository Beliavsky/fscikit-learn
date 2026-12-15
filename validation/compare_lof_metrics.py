"""Full raw LOF algorithm grid; preserve accepted outputs and rejections."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings,importlib,concurrent.futures
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np,sklearn
import lof_metric_reference as ref
ROOT=ref.ROOT;sha=ref.parameters.sha


def inputs():
 paths=[Path(__file__),Path(ref.__file__),Path(ref.parameters.__file__),ROOT/'validation/neighbor_graph_composition_reference.py',ROOT/'app/reference_lof_metrics.f90']
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_outlier','sklearn_neighbor_query','sklearn_neighbor_metric_params',
  'sklearn_distance_metrics','sklearn_neighbor_sparse_query','sklearn_neighbor_tree','sklearn_neighbor_ball_tree','sklearn_boosting_loss']]
 paths += [ROOT/'validation/knn_algorithm_reference.py']
 paths += ref.parameters.reference_inputs()
 for name in ['sklearn.neighbors._lof','sklearn.neighbors._base','sklearn.neighbors._classification','sklearn.neighbors._regression','sklearn.base']:
  paths.append(Path(importlib.import_module(name).__file__))
 return {str(p.resolve()):sha(p) for p in paths}


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 frozen=inputs();binary=sha(a.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 a.report.write_text(json.dumps(dict(status='running',inputs=frozen,executable_sha256=binary),indent=2)+'\n')
 good=[];bad=[];failures=[];groups=0
 for index,c in enumerate(ref.fixtures()):
  if a.smoke and index%37:continue
  values=ref.data(c);wire=ref.request(c,*values);requests.update(wire.encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=ref.source(c,*values)
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as e:
    bad.append(dict(index=index,case=c,request=wire,error=ref.parameters.error_text(e)));continue
  good.append(dict(index=index,case=c,request=wire,want=want))
  for value in want:reference.update(np.asarray(value,dtype=np.float64).tobytes())
  if index%512==0:print('Source LOF configurations:',index,flush=True)
 def run(batch):return subprocess.run([str(a.executable)],input=''.join(v['request'] for v in batch),capture_output=True,text=True)
 def compare(batch,result):
  nonlocal groups
  lines=result.stdout.splitlines()
  if result.returncode or len(lines)!=15*len(batch):
   failures.append(dict(index=batch[0]['index'],case=batch[0]['case'],field='execution/framing',returncode=result.returncode,stdout=result.stdout[-2000:],stderr=result.stderr[-1500:]));return
  for offset,v in enumerate(batch):
   for field,want in enumerate(v['want']):
    actual=np.array([float(t) for t in lines[15*offset+field].split()]);groups+=1;native.update(actual.tobytes())
    discrete=field in [0,5,7,8,9,13,14]
    same=actual.shape==want.shape and (np.array_equal(actual,want) if discrete else np.allclose(actual,want,rtol=3e-10,atol=3e-10,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
 for offset in range(0,len(good),16):
  batch=good[offset:offset+16];result=run(batch)
  if result.returncode or len(result.stdout.splitlines())!=15*len(batch):
   for v in batch:compare([v],run([v]))
  else:compare(batch,result)
 result=dict(status='defined_passed' if not failures else 'failed',scope='smoke' if a.smoke else 'full',configurations=len(good)+len(bad),
  accepted=len(good),groups=groups,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),
  reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),failures=failures,
  rejected_cases=[{k:v for k,v in c.items() if k!='request'} for c in bad],no_reference_substitutions=True,accepted_indices=[v['index'] for v in good])
 a.report.with_name(a.report.stem+'_defined.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Defined LOF comparisons:',len(good),'failures:',len(failures),flush=True)
 if failures:a.report.write_text(json.dumps(result,indent=2)+'\n');raise SystemExit(1)
 rejected=[]
 def reject(v):return v,subprocess.run([str(a.executable)],input=v['request'],capture_output=True,text=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for count,(v,r) in enumerate(pool.map(reject,bad),1):
   text=r.stdout+r.stderr
   if r.returncode and 'fscikit-learn:' in text and not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):rejected.append(v['index'])
   else:failures.append(dict(index=v['index'],case=v['case'],field='rejection',returncode=r.returncode,output=text[-1800:]))
   if count%512==0:print('LOF rejection checks:',count,'/',len(bad),flush=True)
 assert all(sha(p)==value for p,value in frozen.items()) and sha(a.executable)==binary
 result.update(status='passed' if not failures else 'failed',failures=failures,matching_rejections=len(rejected),rejected_indices=rejected,verification_complete=True)
 a.report.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['inputs','failures','rejected_cases','accepted_indices','rejected_indices']})
 if failures:raise SystemExit(1)


if __name__=='__main__':main()
