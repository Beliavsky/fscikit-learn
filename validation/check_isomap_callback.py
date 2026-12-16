"""Validate callable Isomap metrics and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_isomap_callback as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_isomap_callback','compare_isomap_callback','compare_isomap_retained','check_isomap_callback_memory','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.manifold import Isomap
 from sklearn.pipeline import Pipeline
 from sklearn.model_selection import GridSearchCV
 from scipy.sparse import csr_matrix
 guards={}
 messages=dict(nonfinite='Isomap distances must be finite',tree_query='callback tree fit requires dense queries',weights='no native fit weights',empty_radius='query has no neighbors within radius',precomputed_search='precomputed fit distances must be square')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_isomap_callback']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(54,dtype=float).reshape(18,3)
  callback=lambda a,b:float(np.sum(abs(a-b)))
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='nonfinite':Isomap(metric=lambda a,b:np.nan,n_neighbors=4,eigen_solver='dense').fit(x)
    elif name=='tree_query':Isomap(metric=callback,n_neighbors=4,eigen_solver='dense').fit(x).transform(csr_matrix(x[:4]))
    elif name=='weights':Pipeline([('map',Isomap(metric=callback,n_neighbors=4,eigen_solver='dense'))]).fit_transform(x,sample_weight=np.ones(len(x)))
    elif name=='empty_radius':Isomap(metric=callback,n_neighbors=None,radius=.05,eigen_solver='dense').fit(x).transform(x[:4]+1000)
    elif name=='precomputed_search':GridSearchCV(Isomap(metric='precomputed',n_neighbors=4,eigen_solver='dense'),{'n_components':[1,2]},scoring=lambda m,x:-m.n_components,cv=3,error_score='raise').fit(np.abs(x[:,0,None]-x[None,:,0]))
  except (ValueError,TypeError,AttributeError,IndexError,AssertionError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_isomap_callback','reference_isomap_callback','direct'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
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
 target=OUT/'retained_isomap.json'
 with (OUT/'retained_isomap.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/compare_isomap_retained.py'),'--sparse-executable',str(bins['reference_isomap_sparse_features_driver']),'--composition-executable',str(bins['reference_isomap_composition_driver']),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'retained_isomap.log').read_text(errors='replace')[-3500:]
 record=json.loads(target.read_bytes());assert record['status']=='passed'
 records['retained_isomap']={k:record[k] for k in ['status','configurations','groups']}
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_isomap_callback_memory.py'),'--executable',str(bins['test_isomap_callback']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['verification_complete']
 records['callback_memory']=record
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-isomap-callback-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Isomap callable metrics and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
