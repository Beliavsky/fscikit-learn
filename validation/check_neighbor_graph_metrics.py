"""Full checked/O3 graph transformer validation and verified owned cleanup."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_neighbor_graph_metrics as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def reusable_raw(report,executable):
 try:
  recorded={Path(path).resolve():h for path,h in report['inputs'].items()}
  required={ROOT/'validation/compare_neighbor_graph_metrics.py',*[ROOT/'src'/(name+'.f90') for name in ['sklearn_neighbor_sparse_query','sklearn_neighbor_query','sklearn_neighbor_graph']]}
  return (report['scope']=='full' and report['status'] in ['passed','passed_with_limits']
   and report['failures']==[] and report['batch_failures']==[] and report['no_substitutions'] is True
   and report['executable_sha256']==sha(executable) and required<=set(recorded)
   and report['configurations']==report['defined_accepted']+report['unsafe_source_accepted']+report['source_rejections']
   and report['groups']==5*report['defined_accepted'] and report['defined_accepted']>0
   and report['matching_rejections']==report['source_rejections']==len(report['native_rejections'])
   and len(report['unsafe_source_graphs'])==report['unsafe_source_accepted']
   and all(v['safe_native_execution'] and not v['numerical_parity_claimed'] for v in report['unsafe_source_graphs'])
   and all(sha(path)==h for path,h in recorded.items()))
 except (OSError,ValueError,KeyError,TypeError):return False

def main():
 p=json.loads((OUT/'package_report.json').read_bytes());assert p['status']=='passed' and p['tests']==cfg.TESTS
 assert all(sha(path)==h for path,h in p['inputs'].items())
 scripts=['build_neighbor_graph_metrics','check_neighbor_graph_metrics','audit_neighbor_graph_metrics',
  'compare_neighbor_graph_metrics','neighbor_parameter_reference','compare_neighbor_object_queries',
  'neighbor_object_reference','compare_neighbor_graph','check_neighbor_graph_invalid_inputs','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(name+'.py')):sha(ROOT/'validation'/(name+'.py')) for name in scripts}
 work=Path(p['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-neighbor-graph-metrics-')
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:r=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert r.returncode==0,(label,r.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 mods=sorted({v.parent for v in (work/'consumer/build').rglob('*.mod')});archives=sorted((work/'consumer/build').rglob('*.a'));assert archives
 bins={Path(path).stem:Path(path) for path in p['binaries']};profiles={};reused_reports={}
 for profile in ['checked','optimized']:
  if profile=='checked':selected=bins
  else:
   folder=work/'optimized';folder.mkdir(exist_ok=True);objects=[]
   flags=['-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-O3','-funroll-loops','-J'+str(folder),'-I'+str(folder),*['-I'+str(v) for v in mods]]
   for module in ['sklearn_neighbor_sparse_query','sklearn_neighbor_query','sklearn_neighbor_graph']:
    obj=folder/(module+'.o');run([cfg.FC,*flags,'-c',ROOT/'src'/(module+'.f90'),'-o',obj],profile+'_'+module);objects.insert(0,obj)
   selected={}
   for name in cfg.TESTS+cfg.DRIVERS:
    exe=folder/(name+'.exe');source=ROOT/('test' if name in cfg.TESTS else 'app')/(name+'.f90')
    run([cfg.FC,*flags,source,*objects,*archives,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_link');selected[name]=exe
   for name in cfg.TESTS:run([selected[name]],profile+'_'+name)
  guards={}
  for guard,diagnostic in [('weighted_kd','weighted named Minkowski requires brute or BallTree'),('missing_variance','SEuclidean requires V'),('mutated_precomputed','require a live precomputed metric')]:
   v=subprocess.run([str(selected['test_neighbor_graph_metrics']),guard],text=True,capture_output=True,env=env);output=v.stdout+v.stderr
   (OUT/(profile+'_guard_'+guard+'.log')).write_text(output)
   assert v.returncode and diagnostic in output and 'fscikit-learn:' in output and not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   if guard=='missing_variance':assert 'Fit accepted before deferred variance validation' in output
   guards[guard]=dict(returncode=v.returncode,diagnostic=diagnostic,output=output)
  target=OUT/(profile+'_metrics.json')
  try:cached=json.loads(target.read_bytes())
  except (OSError,ValueError):cached={}
  if reusable_raw(cached,selected['reference_neighbor_graph_metrics']):
   reused_reports[target.name]=dict(sha256=sha(target),executable_sha256=cached['executable_sha256'],verified_inputs=len(cached['inputs']))
   print('Reused fingerprint-verified full graph grid:',profile,flush=True)
  else:run([sys.executable,ROOT/'validation/compare_neighbor_graph_metrics.py','--executable',selected['reference_neighbor_graph_metrics'],'--report',target],profile+'_metrics')
  raw=json.loads(target.read_bytes());assert raw['scope']=='full' and raw['status'] in ['passed','passed_with_limits'] and not raw['failures']
  target=OUT/(profile+'_retained.json')
  run([sys.executable,ROOT/'validation/compare_neighbor_graph.py','--profile','release' if profile=='optimized' else 'checked','--executable',selected['reference_neighbor_graph_driver'],'--report',target],profile+'_retained')
  old=json.loads(target.read_bytes());assert old['verification_complete'] and all(v['passed'] for v in old['checks'])
  run([sys.executable,ROOT/'validation/check_neighbor_graph_invalid_inputs.py','--profile','release' if profile=='optimized' else 'checked','--executable',selected['reference_neighbor_graph_driver'],'--report',OUT/(profile+'_invalid.json')],profile+'_invalid')
  v=subprocess.Popen([str(selected['neighbor_graph_metric_memory'])],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env);stdout,stderr=v.communicate();peak=peak_memory(v)
  assert v.returncode==0 and 'design: PASS' in stdout and 0<peak<128*1024**2,(profile,peak,stdout,stderr)
  profiles[profile]=dict(native_suites=cfg.TESTS,guards=guards,binaries={name:dict(sha256=sha(path),bytes=path.stat().st_size) for name,path in selected.items()},metrics={k:raw[k] for k in ['configurations','accepted','defined_accepted','unsafe_source_accepted','groups','source_rejections','matching_rejections','input_sha256','reference_output_sha256','native_output_sha256','executable_sha256']},retained_fixtures=old['fixtures'],memory=dict(peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_training_bytes=30000*200000*8,stdout=stdout,stderr=stderr))
  print(profile,'full graph metrics, retained graphs, guards and memory PASS',flush=True)
 assert all(sha(path)==h for path,h in dict(p['inputs'],**frozen).items())
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 result=dict(status='passed',profiles=profiles,reused_reports=reused_reports,inputs=frozen,optimized_scope=['src/sklearn_neighbor_sparse_query.f90','src/sklearn_neighbor_query.f90','src/sklearn_neighbor_graph.f90'],cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('*') if path.is_file() and path.name not in ['report.json','audit_report.json']})
 (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n');print('Graph transformer validation passed; owned build removed')
if __name__=='__main__':main()
