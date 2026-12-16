"""Validate HDBSCAN metric consumers, retain evidence, remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_hdbscan_metrics as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_hdbscan_metrics','compare_hdbscan_metrics','compare_hdbscan','compare_hdbscan_sparse','compare_hdbscan_csr_features','check_hdbscan_sparse','check_minibatch_sparse_memory','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={}
 for name,message in [('variance','V count differs from features'),('callback_keywords','HDBSCAN callback keyword parameters'),('sample_zero','HDBSCAN min_samples must be positive or None'),('store_none_string','HDBSCAN store_centers must be centroid')]:
  run=subprocess.run([str(bins['test_hdbscan_metrics']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  if name in ['sample_zero','store_none_string']:
   from sklearn.cluster import HDBSCAN
   import numpy as np
   kw=dict(min_samples=0) if name=='sample_zero' else dict(store_centers='none')
   try:HDBSCAN(**kw).fit(np.arange(48,dtype=float).reshape(24,2))
   except (ValueError,TypeError) as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
   else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_hdbscan_metrics','reference_hdbscan_metrics','direct'),('compare_hdbscan','reference_hdbscan_driver','retained_dense'),('compare_hdbscan_sparse','reference_hdbscan_driver','retained_precomputed'),('compare_hdbscan_csr_features','reference_hdbscan_csr_features_driver','retained_csr_features'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search'),('check_hdbscan_sparse','test_hdbscan_sparse','retained_graph_guards_memory')]:
  target=OUT/(name+'.json')
  reuse=False
  if name=='direct' and target.exists():
   cached=json.loads(target.read_bytes())
   reuse=cached.get('status')=='passed' and all(sha(p)==h for p,h in dict(cached['inputs'],**cached['source_sha256']).items())
  if not reuse:
   with (OUT/(name+'.log')).open('w') as log:
    run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed'] if k in record}
  for key in ['checks','direct_matches','source_center_corrections']:
   if key in record:records[name][key]=len(record[key])
  print(name,records[name],flush=True)
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['test_hdbscan_csr_features'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 output,error=proc.communicate();peak=peak_memory(proc)
 assert proc.returncode==0 and 0<peak<128*1024**2,(proc.returncode,peak,output,error)
 records['retained_feature_memory']=dict(peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_feature_bytes=6*200000000*8)
 (OUT/'feature_memory.json').write_text(json.dumps(dict(records['retained_feature_memory'],stdout=output,stderr=error,executable_sha256=sha(bins['test_hdbscan_csr_features'])),indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-hdbscan-metrics-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('HDBSCAN metric comparisons and retained searches PASS; owned build removed',flush=True)

if __name__=='__main__':main()
