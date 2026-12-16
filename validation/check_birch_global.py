"""Validate callable hierarchy connectivity and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_birch_global as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_birch_global','compare_birch_global','compare_birch_composition','compare_birch','compare_sparse_birch','compare_sparse_neighbors','compare_sparse_multioutput','compare_neighbor_graph_search','neighbor_graph_search_reference','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import Birch
 from sklearn.base import BaseEstimator,ClusterMixin
 class ShortLabels(ClusterMixin,BaseEstimator):
  def fit_predict(self,x,y=None):return np.zeros(len(x)-1,dtype=int)
 guards={}
 for name,message in [('unsupported','needs a custom fit_predict adapter'),('missing_reset','needs a custom reset adapter'),('empty','global clusterer estimator is unallocated'),('nested_none','nested BIRCH n_clusters estimator is unallocated'),('short','labels must match subcluster count')]:
  run=subprocess.run([str(bins['test_birch_global']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  if name in ['missing_reset','empty']:
   guards[name]['scope']='Native owned box and constructor-reset adapter invariant';continue
  x=np.arange(54,dtype=float).reshape(18,3)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='unsupported':Birch(n_clusters=object()).fit(x)
    elif name=='nested_none':Birch(n_clusters=None).set_params(n_clusters__eps=1.)
    elif name=='short':Birch(threshold=.01,branching_factor=2,n_clusters=ShortLabels()).fit(x)
  except (ValueError,TypeError,AttributeError,IndexError) as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_birch_global','reference_birch_global','direct'),('compare_birch_composition','reference_birch_composition','retained_transformers'),('compare_birch','reference_birch_driver','retained_dense'),('compare_sparse_birch','reference_sparse_birch_driver','retained_csr'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)]
   if script=='compare_birch':command+=['--results-dir',str(OUT/'dense_data')]
   run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases','passed_groups','verification_complete'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  print(name,records[name],flush=True)
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['test_birch_composition']),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 output,error=proc.communicate();peak=peak_memory(proc);limit=128*1024**2
 assert proc.returncode==0 and 0<peak<limit and 'BIRCH CSR graph memory PASS' in output,(proc.returncode,peak,output,error)
 records['sparse_graph_memory']=dict(peak_working_set_bytes=peak,limit_bytes=limit,dense_design_bytes=400*100000*8)
 (OUT/'memory.json').write_text(json.dumps(dict(records['sparse_graph_memory'],stdout=output,stderr=error,executable_sha256=sha(bins['test_birch_composition'])),indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-birch-global-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('BIRCH global estimators and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
