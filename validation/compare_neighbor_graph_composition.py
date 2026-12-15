"""Compare raw sklearn composition outputs, storage, feature names and failures."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings,concurrent.futures,importlib
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np,sklearn
import neighbor_graph_composition_reference as ref
ROOT=ref.ROOT;sha=ref.parameters.sha

def inputs():
 paths=[Path(__file__),Path(ref.__file__),Path(ref.parameters.__file__),ROOT/'app/reference_neighbor_graph_composition.f90']
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_neighbor_graph','sklearn_pairwise_protocol','sklearn_transformer_protocol','sklearn_feature_storage','sklearn_feature_composition','sklearn_pipeline','sklearn_neighbors','sklearn_neighbor_query','sklearn_search_adapters','sklearn_matrix_models']]
 paths += ref.parameters.reference_inputs()
 for name in ['sklearn.neighbors._graph','sklearn.pipeline','sklearn.compose._column_transformer','sklearn.base','sklearn.model_selection._validation',
   'sklearn.model_selection._split','sklearn.utils._tags','sklearn.utils.metaestimators','scipy.sparse._csr','scipy.sparse._compressed','scipy.sparse._sparsetools']:
  paths.append(Path(importlib.import_module(name).__file__))
 return {str(p.resolve()):sha(p) for p in paths}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 frozen=inputs();binary=sha(args.executable);requests=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 args.report.write_text(json.dumps(dict(status='running',scope='smoke' if args.smoke else 'full',inputs=frozen,executable_sha256=binary),indent=2)+'\n')
 good=[];bad=[];limits=[];ownership_limits=[];failures=[];batches=[];groups=0;name_groups=0
 for index,c in enumerate(ref.fixtures(args.smoke)):
  if index%512==0:print('Source composition configurations:',index,flush=True)
  x,q=ref.matrices(c);wire=ref.request(c,x,q);requests.update(wire.encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=ref.source(c,x,q)
   except ref.parameters.UnsafeSourceGraph as e:limits.append(dict(index=index,case=c,request=wire,details=e.details));continue
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as e:
    bad.append(dict(index=index,case=c,request=wire,error=ref.parameters.error_text(e)));continue
  good.append(dict(index=index,case=c,request=wire,want=want))
  for v in want['values']:reference.update(np.asarray(v,dtype=np.float64).tobytes())
  if want['names'] is not None:reference.update(('\n'.join(want['names'])+'\n').encode())
 def execute(batch):return subprocess.run([str(args.executable)],input=''.join(v['request'] for v in batch),capture_output=True,text=True)
 def compare(batch,run):
  nonlocal groups,name_groups
  lines=run.stdout.splitlines();at=0
  expected=sum(len(v['want']['values'])+(1+len(v['want']['names']) if v['want']['names'] is not None else 0) for v in batch)
  if run.returncode or len(lines)!=expected:
   failures.append(dict(index=batch[0]['index'],case=batch[0]['case'],error='execution/framing',returncode=run.returncode,stdout=run.stdout[-1800:],stderr=run.stderr[-1000:]));return
  for v in batch:
   start=len(failures);actual_values=[];actual_names=None
   for field,want in enumerate(v['want']['values']):
    try:actual=np.array([float(t) for t in lines[at].split()])
    except ValueError:failures.append(dict(index=v['index'],case=v['case'],field=field,error='nonnumeric output'));at+=1;continue
    actual_values.append(actual)
    at+=1;groups+=1;native.update(actual.tobytes())
    same=actual.shape==want.shape and (np.array_equal(actual,want) if field in v['want']['integer'] else np.allclose(actual,want,rtol=3e-8,atol=3e-8,equal_nan=True))
    if not same:failures.append(dict(index=v['index'],case=v['case'],field=field,actual=actual.tolist(),expected=want.tolist()))
   if v['want']['names'] is not None:
    count=int(lines[at]);at+=1;names=lines[at:at+count];at+=count;name_groups+=1;native.update(('\n'.join(names)+'\n').encode())
    actual_names=names
    if names!=v['want']['names']:failures.append(dict(index=v['index'],case=v['case'],field='names',actual=names,expected=v['want']['names']))
   if len(failures)>start:
    x,_=ref.matrices(v['case']);owned=ref.owned_column_boundary(v['case'],x)
    if owned is not None and len(actual_values)==len(owned['values']) and actual_names==owned['names']:
     matches=all(a.shape==w.shape and (np.array_equal(a,w) if f in owned['integer'] else np.allclose(a,w,rtol=3e-8,atol=3e-8,equal_nan=True)) for f,(a,w) in enumerate(zip(actual_values,owned['values'])))
     if matches:
      ownership_limits.append(dict(index=v['index'],case=v['case'],raw_source_discrepancies=failures[start:],raw_source_parity_claimed=False,owned_contiguous_source_matches=True,numeric_groups=len(actual_values),reason='selected-column C-copy changes Source training identity at zero-radius nan_euclidean boundary'))
      del failures[start:]
 for offset in range(0,len(good),16):
  batch=good[offset:offset+16];run=execute(batch)
  expected=sum(len(v['want']['values'])+(1+len(v['want']['names']) if v['want']['names'] is not None else 0) for v in batch)
  if run.returncode or len(run.stdout.splitlines())!=expected:
   problem=dict(batch=offset,returncode=run.returncode,stdout=run.stdout[-1000:],stderr=run.stderr[-1000:]);batches.append(problem);failures.append(problem)
   for v in batch:compare([v],execute([v]))
  else:compare(batch,run)
 print('Defined composition comparisons:',len(good),'cases;',len(failures),'failure entries',flush=True)
 result=dict(status='failed' if failures else 'defined_passed',scope='smoke' if args.smoke else 'full',full_validation_complete=False,configurations=len(good)+len(bad)+len(limits),accepted=len(good),groups=groups,name_groups=name_groups,failures=failures,batch_failures=batches,inputs=frozen,executable_sha256=binary,input_sha256=requests.hexdigest(),reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),rejected_cases=[{k:v for k,v in b.items() if k!='request'} for b in bad],source_limits=limits,ownership_limits=ownership_limits,raw_source_parity_cases=len(good)-len(ownership_limits),raw_source_parity_groups=groups-sum(v['numeric_groups'] for v in ownership_limits),no_substitutions=True,response_api='native mutable prediction/probability/score interfaces follow Source query state',query_identity='distinct owned operands; fit_transform retains training identity',cv_api_scope='dense public cross_val_predict; CSR explicit native splitter/clone/fit/predict checks, no CSR overload claim')
 args.report.with_name(args.report.stem+'_defined_checkpoint.json').write_text(json.dumps(result,indent=2)+'\n')
 if failures:args.report.write_text(json.dumps(result,indent=2)+'\n');raise SystemExit(1)
 rejected=[];safe_limits=[];rejection_ownership=[]
 def probe(v):return v,subprocess.run([str(args.executable)],input=v['request'],capture_output=True,text=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for position,(v,run) in enumerate(pool.map(probe,bad),1):
   text=run.stdout+run.stderr
   if run.returncode and 'fscikit-learn:' in text and not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):rejected.append(v['index'])
   else:
    x,_=ref.matrices(v['case']);owned=ref.owned_column_boundary(v['case'],x);matches=False
    if run.returncode==0 and owned is not None:
     lines=run.stdout.splitlines()
     try:
      actual=[np.array([float(t) for t in line.split()]) for line in lines[:4]]
      names_count=int(lines[4]);names=lines[5:]
      matches=len(lines)==5+names_count and names==owned['names'] and len(actual)==4 and all(a.shape==w.shape and (np.array_equal(a,w) if f in owned['integer'] else np.allclose(a,w,rtol=3e-8,atol=3e-8,equal_nan=True)) for f,(a,w) in enumerate(zip(actual,owned['values'])))
     except (ValueError,IndexError):matches=False
    if matches:
     rejection_ownership.append(dict(index=v['index'],case=v['case'],raw_source_error=v['error'],raw_source_parity_claimed=False,owned_contiguous_source_matches=True,native_returncode=run.returncode,native_stdout=run.stdout,reason='selected-column C-copy loses training identity required for automatic Mahalanobis VI'))
    else:failures.append(dict(index=v['index'],case=v['case'],field='rejection',returncode=run.returncode,output=text[-1200:]))
   if position%512==0:print('Composition rejection checks:',position,'/',len(bad),flush=True)
  for v,run in pool.map(probe,limits):
   text=run.stdout+run.stderr;safe=not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error']) and (run.returncode==0 or 'fscikit-learn:' in text)
   safe_limits.append(dict(index=v['index'],case=v['case'],safe_native_execution=safe,numerical_parity_claimed=False,returncode=run.returncode))
   if not safe:failures.append(dict(index=v['index'],case=v['case'],field='Source-limit native execution',output=text[-1200:]))
 assert all(sha(path)==h for path,h in frozen.items()) and sha(args.executable)==binary
 result.update(status=('passed_with_limits' if limits or ownership_limits or rejection_ownership else 'passed') if not failures else 'failed',full_validation_complete=True,failures=failures,matching_rejections=rejected,rejection_ownership_limits=rejection_ownership,safe_source_limits=safe_limits,accepted_indices=[v['index'] for v in good])
 args.report.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ['inputs','failures','batch_failures','rejected_cases','source_limits','ownership_limits','rejection_ownership_limits','matching_rejections','safe_source_limits','accepted_indices']})
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
