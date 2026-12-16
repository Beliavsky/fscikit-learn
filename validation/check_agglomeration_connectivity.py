"""Validate callable hierarchy connectivity and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_agglomeration_connectivity as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_agglomeration_connectivity','compare_agglomeration_connectivity','compare_agglomerative_cut','compare_feature_agglomeration','compare_neighbor_graph_search','neighbor_graph_search_reference','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import AgglomerativeClustering
 guards={}
 for name,message in [('empty','exactly one storage type'),('both','exactly one storage type'),('shape','connectivity must match sample count'),('nan','connectivity must be finite'),('zero','n_clusters must be positive or None'),('full_string','compute_full_tree must be boolean or auto')]:
  run=subprocess.run([str(bins['test_agglomeration_connectivity']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  if name=='both':
   guards[name]['scope']='Native owned graph box must select exactly one storage representation';continue
  kw={}
  if name=='empty':kw['connectivity']=lambda x:None
  elif name=='shape':kw['connectivity']=lambda x:np.ones((len(x)-1,len(x)-1))
  elif name=='nan':kw['connectivity']=lambda x:np.full((len(x),len(x)),np.nan)
  elif name=='zero':kw['n_clusters']=0
  elif name=='full_string':kw['compute_full_tree']='true'
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');AgglomerativeClustering(**kw).fit(np.arange(48,dtype=float).reshape(12,4))
  except (ValueError,TypeError) as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_agglomeration_connectivity','reference_agglomeration_connectivity','direct'),('compare_agglomerative_cut','reference_agglomerative_cut_driver','retained_cuts'),('compare_feature_agglomeration','reference_feature_agglomeration_driver','retained_feature'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  print(name,records[name],flush=True)
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['test_agglomeration_connectivity']),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 output,error=proc.communicate();peak=peak_memory(proc);limit=96*1024**2
 assert proc.returncode==0 and 0<peak<limit and 'Sparse callback memory PASS' in output,(proc.returncode,peak,output,error)
 records['sparse_callback_memory']=dict(peak_working_set_bytes=peak,limit_bytes=limit,dense_connectivity_bytes=4000**2*8)
 (OUT/'memory.json').write_text(json.dumps(dict(records['sparse_callback_memory'],stdout=output,stderr=error,executable_sha256=sha(bins['test_agglomeration_connectivity'])),indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-agglomeration-connectivity-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Callable agglomeration connectivity and retained searches PASS; owned build removed',flush=True)

if __name__=='__main__':main()
