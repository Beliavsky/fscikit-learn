"""Validate callable hierarchy connectivity and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_affinity_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_affinity_composition','compare_affinity_composition','compare_affinity_state','compare_sparse_affinity','compare_sparse_neighbors','check_sparse_affinity_memory','compare_birch_global','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import AffinityPropagation
 from sklearn.pipeline import Pipeline
 from sklearn.model_selection import GridSearchCV
 from scipy.sparse import csr_matrix
 guards={}
 for name in ['precomputed_predict','sparse_precomputed','weights','transform','damping','default_score']:
  run=subprocess.run([str(bins['test_affinity_composition']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(54,dtype=float).reshape(18,3)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='precomputed_predict':AffinityPropagation(affinity='precomputed',random_state=42).fit(x@x.T).predict(x@x.T)
    elif name=='sparse_precomputed':AffinityPropagation(affinity='precomputed').fit(csr_matrix(x@x.T))
    elif name=='weights':Pipeline([('ap',AffinityPropagation())]).fit(x,sample_weight=np.ones(len(x)))
    elif name=='transform':Pipeline([('ap',AffinityPropagation(random_state=42))]).fit(x).transform(x)
    elif name=='damping':AffinityPropagation(damping=1.).fit(x)
    elif name=='default_score':GridSearchCV(AffinityPropagation(),{'damping':[.6,.8]},cv=3).fit(x)
  except (ValueError,TypeError,AttributeError,IndexError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_affinity_composition','reference_affinity_composition','direct'),('compare_affinity_state','reference_affinity_state_driver','retained_state'),('compare_sparse_affinity','reference_sparse_affinity_driver','retained_sparse'),('compare_birch_global','reference_birch_global','retained_global'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)]
   if script=='compare_mean_shift_neighbors':command+=['--workers','2']
   run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases','passed_groups','verification_complete','paired_rejections'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  print(name,records[name],flush=True)
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_sparse_affinity_memory.py'),'--executable',str(bins['test_sparse_affinity']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['verification_complete']
 records['retained_sparse_memory']=record
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-affinity-composition-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('AffinityPropagation composition and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
