"""Validate OPTICS metric consumers, retain evidence, remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_optics_metrics as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_optics_metrics','compare_optics_metrics','compare_optics','compare_optics_graph','compare_sparse_optics','compare_optics_core_chunks','compare_sparse_neighbors','compare_sparse_multioutput','compare_neighbor_graph_search','neighbor_graph_search_reference','check_sparse_optics_memory','check_optics_core_chunk_memory','compare_pairwise_dispatch','compare_kernel_sparse']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={}
 for name,message in [('kd_metric','metric is not supported by KDTree'),('leaf','leaf_size must be positive'),('variance','SEuclidean V length differs from features'),('callback_kd','KDTree does not support callable metrics'),('eps_sentinel','OPTICS eps must be nonnegative or None'),('sample_sentinel','OPTICS sample fraction must be in [0,1]'),('cluster_zero','OPTICS min_cluster_size must be at least two or None'),('cluster_sentinel','OPTICS cluster fraction must be in [0,1]')]:
  run=subprocess.run([str(bins['test_optics_metrics']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  if name in ['eps_sentinel','sample_sentinel','cluster_zero','cluster_sentinel']:
   from sklearn.cluster import OPTICS
   import numpy as np
   kw={'eps_sentinel':dict(eps=-1.),'sample_sentinel':dict(min_samples=-1.),'cluster_zero':dict(min_cluster_size=0),'cluster_sentinel':dict(min_cluster_size=-1.)}[name]
   try:OPTICS(**kw).fit(np.arange(36,dtype=float).reshape(18,2))
   except (ValueError,TypeError) as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
   else:raise AssertionError(('Source accepted invalid control',name))

 records={}
 for script,exe,name,extra in [('compare_optics_metrics','reference_optics_metrics','direct',[]),('compare_optics','reference_optics_driver','retained_dense',['--results-dir',str(OUT/'retained_dense_data')]),('compare_optics_graph','reference_optics_graph_driver','retained_graph',['--allow-rounding-certificates']),('compare_sparse_optics','reference_sparse_optics_driver','retained_sparse',[]),('compare_optics_core_chunks','reference_optics_core_chunks_driver','retained_core_chunks',[]),('compare_pairwise_dispatch','reference_pairwise_dispatch_driver','retained_minkowski_dispatch',['--start','3360','--stop','3560']),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search',[]),('check_sparse_optics_memory','test_sparse_optics','retained_feature_memory',[]),('check_optics_core_chunk_memory','test_optics_core_chunks','retained_core_memory',[])]:
  target=OUT/(name+'.json')
  reuse=False
  if target.exists():
   cached=json.loads(target.read_bytes())
   if name=='direct':
    reuse=cached.get('status')=='passed' and all(sha(p)==h for p,h in dict(cached['inputs'],**cached['source_sha256']).items())
   elif name in ['retained_sparse','retained_core_chunks']:
    reuse=cached.get('verification_complete',False) and cached['executable_sha256']==sha(bins[exe]) and all(sha(p)==h for p,h in dict(cached['source_sha256'],**cached['inputs_sha256']).items())
   elif name=='retained_graph':
    import sklearn
    reuse=(cached['executable_sha256']==sha(bins[exe]) and cached['validator_sha256']==sha(ROOT/'validation'/(script+'.py')) and cached['source_sha256']==sha(ROOT/'src/sklearn_optics.f90') and cached['reference_sha256']==sha(Path(sklearn.__file__).parent/'cluster/_optics.py') and all(sha(p)==h for p,h in cached['native_sha256'].items()))
  if not reuse:
   with (OUT/(name+'.log')).open('w') as log:
    run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failed_configurations',0) and not record.get('failures',[]) and not record.get('differences',[])
  records[name]={k:record[k] for k in ['status','configurations','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','verification_complete','peak_working_set_bytes','limit_bytes','exact_configurations'] if k in record}
  if 'checks' in record:records[name]['checks']=len(record['checks'])
  if 'rejections' in record:records[name]['rejections']=len(record['rejections'])
  if 'certificates' in record:records[name]['retained_roundoff_certificates']=len(record['certificates'])
  print(name,records[name],flush=True)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-optics-metrics-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('OPTICS metric comparisons and retained searches PASS; owned build removed',flush=True)

if __name__=='__main__':main()
