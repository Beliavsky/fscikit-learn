"""Validate checked/O3 supervised query adapters and remove their owned build."""
from pathlib import Path
import ast,hashlib,json,os,shutil,stat,subprocess,sys,tempfile
import build_neighbor_metric_parameters as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def helper_inputs(paths):
 pending=list(paths);seen=set(paths)
 while pending:
  path=pending.pop()
  for node in ast.walk(ast.parse(path.read_bytes())):
   names=[node.module] if isinstance(node,ast.ImportFrom) else [v.name for v in node.names] if isinstance(node,ast.Import) else []
   for name in names:
    if not name:continue
    local=ROOT/'validation'/(name.split('.')[0]+'.py')
    if local.is_file() and local not in seen:seen.add(local);pending.append(local)
 return sorted(seen)

def main():
 p=json.loads((OUT/'package_report.json').read_text());assert p['status']=='passed' and p['tests']==cfg.TESTS
 assert all(sha(path)==h for path,h in p['inputs'].items())
 work=Path(p['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-neighbor-metric-parameters-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 scripts=['audit_neighbor_metric_parameters','check_neighbor_metric_parameters','compare_neighbor_parameter_queries','compare_neighbor_parameter_outputs','compare_neighbor_object_queries','compare_neighbor_object_outputs','compare_neighbor_fallback_metrics','compare_neighbor_fallback_metric_queries','check_supervised_neighbor_queries','compare_supervised_neighbor_queries','compare_supervised_neighbor_metrics','compare_supervised_neighbor_metric_queries','compare_neighbor_outputs','compare_neighbor_classification_outputs','compare_sparse_neighbors','check_minibatch_sparse_memory']
 frozen={str(path):sha(path) for path in helper_inputs([ROOT/'validation'/(v+'.py') for v in scripts])}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 def run(command,label):
  with (OUT/(label+'.log')).open('w') as log:r=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert r.returncode==0,(label,r.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-4000:])
 bins={Path(path).stem:Path(path) for path in p['binaries']};profiles={};reused_reports={}
 def raw_report(script,executable,target,label):
  # Harness-only repairs need not repeat an unchanged executable/fixture grid.
  # Require the actual verifier and native source fingerprints, every recorded
  # input hash, and the complete executable hash before reusing evidence.
  try:
   saved=json.loads(target.read_text())
   recorded={Path(path).resolve():value for path,value in saved['inputs'].items()}
   valid=(saved['status'] in ['passed','passed_with_limits'] and saved['failures']==[]
          and saved['no_substitutions'] is True and saved['executable_sha256']==sha(executable)
          and (ROOT/'validation'/(script+'.py')).resolve() in recorded
          and (ROOT/'src/sklearn_neighbors.f90').resolve() in recorded
          and all(sha(path)==value for path,value in recorded.items()))
  except (OSError,ValueError,KeyError,TypeError):valid=False
  if valid:
   reused_reports[str(target.relative_to(OUT))]=dict(sha256=sha(target),executable_sha256=saved['executable_sha256'],verified_inputs=len(recorded))
   print('Reused fingerprint-verified raw grid:',label,flush=True)
   return saved
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',executable,'--report',target],label)
  return json.loads(target.read_text())
 mods=sorted({v.parent for v in (work/'consumer/build').rglob('*.mod')});archives=sorted((work/'consumer/build').rglob('*.a'));assert archives
 for profile in ['checked','optimized']:
  native=[]
  if profile=='checked':selected=bins
  else:
   folder=work/'optimized';folder.mkdir(exist_ok=True);objects=[]
   flags=['-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-O3','-funroll-loops','-J'+str(folder),'-I'+str(folder),*['-I'+str(m) for m in mods]]
   for module in ['sklearn_neighbor_metric_params','sklearn_pairwise_distances','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors']:
    obj=folder/(module+'.o');run([cfg.FC,*flags,'-c',ROOT/'src'/(module+'.f90'),'-o',obj],'optimized_'+module);objects.insert(0,obj)
   selected={}
   for name in cfg.TESTS+cfg.DRIVERS:
    source=ROOT/('test' if name in cfg.TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
    run([cfg.FC,*flags,source,*objects,*archives,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],'optimized_'+name+'_link')
    selected[name]=exe
   for name in cfg.TESTS:run([selected[name]],'optimized_'+name);native.append(name)
  for guard,diagnostic in [('unfitted_k','nearest_neighbors is not fitted'),('unfitted_radius','radius neighbors is not fitted')]:
   r=subprocess.run([str(selected['test_supervised_neighbor_queries']),guard],env=env,text=True,capture_output=True);output=r.stdout+r.stderr
   (OUT/(profile+'_guard_'+guard+'.log')).write_text(output)
   assert r.returncode and diagnostic in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),(profile,guard,output)
  named_reports={}
  for label,script,driver in [('parameter_queries','compare_neighbor_parameter_queries','reference_neighbor_parameter_queries'),('parameter_outputs','compare_neighbor_parameter_outputs','reference_neighbor_parameter_outputs')]:
   target=OUT/(profile+'_'+label+'.json')
   report=raw_report(script,selected[driver],target,profile+'_'+label)
   assert report['status'] in ['passed','passed_with_limits'] and not report['failures']
   named_reports[label]={key:report[key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256','native_output_sha256','executable_sha256']}
  named_guards={}
  for guard,diagnostic in [('weighted_kd','weighted named Minkowski requires brute or BallTree'),('missing_variance','SEuclidean requires V'),('mahalanobis_csr','named Mahalanobis does not support sparse queries')]:
   probe=subprocess.run([str(selected['test_neighbor_metric_parameters']),guard],env=env,text=True,capture_output=True);output=probe.stdout+probe.stderr
   (OUT/(profile+'_parameter_guard_'+guard+'.log')).write_text(output)
   assert probe.returncode and diagnostic in output and 'fscikit-learn:' in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),(profile,guard,output)
   if guard=='missing_variance':assert 'Named parameter fit accepted before deferred query' in output
   named_guards[guard]=dict(returncode=probe.returncode,diagnostic=diagnostic,output=output)
  object_reports={}
  for label,script,driver in [('object_queries','compare_neighbor_object_queries','reference_neighbor_object_queries'),('object_outputs','compare_neighbor_object_outputs','reference_neighbor_object_outputs')]:
   target=OUT/(profile+'_'+label+'.json')
   report=raw_report(script,selected[driver],target,profile+'_'+label)
   assert report['status'] in ['passed','passed_with_limits'] and not report['failures']
   object_reports[label]={key:report[key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256','native_output_sha256','executable_sha256']}
  object_guards={}
  for guard,diagnostic in [('kd_covariance','metric object is not valid for KDTree'),('brute_radius','brute radius queries require a named metric'),('empty_csr','metric object sparse query requires stored data'),('scalar_uniform','scalar uniform class mode requires a named metric'),('radius_classifier','brute radius queries require a named metric'),('radius_regressor','brute radius queries require a named metric')]:
   probe=subprocess.run([str(selected['test_neighbor_metric_objects']),guard],env=env,text=True,capture_output=True);output=probe.stdout+probe.stderr
   (OUT/(profile+'_object_guard_'+guard+'.log')).write_text(output)
   assert probe.returncode and diagnostic in output and 'fscikit-learn:' in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),(profile,guard,output)
   object_guards[guard]=dict(returncode=probe.returncode,diagnostic=diagnostic,output=output)
  raw=OUT/(profile+'_queries.json')
  run([sys.executable,ROOT/'validation/compare_neighbor_fallback_metric_queries.py','--executable',selected['reference_supervised_neighbor_queries'],'--report',raw],profile+'_queries')
  query=json.loads(raw.read_text());assert query['status']=='passed' and not query['failures'] and query['matching_rejections']==query['source_rejections']
  target=OUT/(profile+'_metrics.json')
  run([sys.executable,ROOT/'validation/compare_neighbor_fallback_metrics.py','--executable',selected['reference_supervised_neighbor_metrics'],'--report',target],profile+'_metrics')
  metric=json.loads(target.read_text());assert metric['status']=='passed' and not metric['failures']
  for guard,diagnostic in [('infinity','X contains infinity'),('nan_nonmissing','X contains NaN or infinity'),('sparse','unsupported sparse neighbor metric'),('mutable_reject','X contains NaN or infinity'),('bad_tree','metric is not supported by BallTree')]:
   probe=subprocess.run([str(selected['test_neighbor_fallback_metrics']),guard],env=env,text=True,capture_output=True);output=probe.stdout+probe.stderr
   (OUT/(profile+'_metric_guard_'+guard+'.log')).write_text(output)
   assert probe.returncode and diagnostic in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),(profile,guard,output)
  extended={}
  for name,script,driver in [('queries','compare_supervised_neighbor_metric_queries','reference_supervised_neighbor_queries'),('metrics','compare_supervised_neighbor_metrics','reference_supervised_neighbor_metrics')]:
   target=OUT/(profile+'_extended_'+name+'.json')
   run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',selected[driver],'--report',target],profile+'_extended_'+name)
   report=json.loads(target.read_text());assert report['status'] in ['passed','passed_with_limits'] and not report['failures']
   extended[name]={key:report[key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256','native_output_sha256','executable_sha256']}
  retained={}
  for name in ['regression','classification']:
   script='compare_neighbor_outputs' if name=='regression' else 'compare_neighbor_classification_outputs'
   driver='reference_neighbor_outputs_driver' if name=='regression' else 'reference_neighbor_classification_outputs_driver'
   target=OUT/(profile+'_'+name+'.json')
   run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',selected[driver],'--report',target,'--reference-cache',OUT/(name+'_source_cache.json')],profile+'_'+name)
   report=json.loads(target.read_text());assert report['strict_parity'] and not report['differences']
   assert report['source_sha256']==p['inputs'][str(ROOT/'src/sklearn_neighbors.f90')]
   retained[name]={key:report[key] for key in ['configurations','groups','strict_parity','failed_comparison_groups','input_sha256']}
  folder=OUT/(profile+'_sparse');folder.mkdir(exist_ok=True)
  run([sys.executable,ROOT/'validation/compare_sparse_neighbors.py','--executable',selected['reference_sparse_neighbors_driver'],'--results-dir',folder],profile+'_sparse')
  sparse=json.loads((folder/'sparse_neighbors.json').read_text());assert sparse['verification_complete'] and all(v['passed'] for v in sparse['checks'])
  from check_minibatch_sparse_memory import peak_memory
  process=subprocess.Popen([str(selected['supervised_neighbor_query_memory'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
  stdout,stderr=process.communicate();peak=peak_memory(process)
  assert process.returncode==0 and 'Supervised 30000-by-200000 CSR queries avoid dense training design: PASS' in stdout and 0<peak<128*1024**2,(profile,peak,stdout,stderr)
  profiles[profile]=dict(named_reports=named_reports,named_guards=named_guards,object_reports=object_reports,object_guards=object_guards,native_suites=p['tests'] if profile=='checked' else native,binaries={name:dict(sha256=sha(path),bytes=path.stat().st_size) for name,path in selected.items()},queries={key:query[key] for key in ['configurations','accepted','matching_rejections','source_rejections','groups','input_sha256','executable_sha256']},metrics={key:metric[key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256','native_output_sha256','executable_sha256']},extended=extended,retained=retained,sparse=dict(fixtures=sparse['fixtures'],groups=len(sparse['checks']),source_rejections=len(sparse['source_rejections'])),memory=dict(peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_training_bytes=30000*200000*8,stdout=stdout,stderr=stderr))
  print(profile,'supervised queries, retained predictions and memory PASS',flush=True)
 assert all(sha(path)==h for path,h in dict(p['inputs'],**frozen).items())
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 result=dict(status='passed',profiles=profiles,reused_reports=reused_reports,inputs=frozen,optimized_scope=['src/'+v+'.f90' for v in ['sklearn_neighbor_metric_params','sklearn_pairwise_distances','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors']],cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('*') if path.is_file() and path.name not in ['report.json','audit_report.json']})
 (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n');print('Named metric-parameter validation passed; owned build removed')

if __name__=='__main__':main()
