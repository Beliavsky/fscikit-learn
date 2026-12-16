"""Validate SpectralClustering callable affinities/searches and remove the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_spectral_cluster_search as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 # The numeric eigensolvers and label assignment are unchanged from the last
 # committed baseline. Keep raw disconnected-graph differences explicit.
 baseline='cb09072c'
 preserved={}
 for name in ['sklearn_spectral.f90','sklearn_arpack.f90','sklearn_lobpcg.f90','sklearn_shift_invert.f90']:
  path=ROOT/'src'/name
  prior=subprocess.run(['git','show',baseline+':src/'+name],cwd=ROOT,capture_output=True,check=True).stdout
  assert prior.replace(b'\r\n',b'\n')==path.read_bytes().replace(b'\r\n',b'\n'),name
  preserved[name]=sha(path)
 import re
 prior=subprocess.run(['git','show',baseline+':src/sklearn_cluster.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode()
 current=(ROOT/'src/sklearn_cluster.f90').read_text()
 for name in ['spectral_finish','spectral_finish_iterative']:
  pattern=r'(?ms)^  subroutine '+name+r'\(.*?^  end subroutine'
  assert re.search(pattern,prior).group()==re.search(pattern,current).group(),name
 scripts=['check_spectral_cluster_search','compare_spectral_cluster_search','compare_spectral_cluster_solvers','check_spectral_callback_memory','compare_birch_global','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import SpectralClustering
 from sklearn.pipeline import Pipeline
 from sklearn.model_selection import GridSearchCV
 guards={}
 messages=dict(tol_negative='typed eigen_tol must be nonnegative',tol_nan='typed eigen_tol must be finite',components_zero='n_components must be positive or None',weights='spectral_clustering fit does not accept sample_weight',predict='predict',default_score='no default target-free score')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_spectral_cluster_search']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(72,dtype=float).reshape(24,3)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='tol_negative':SpectralClustering(eigen_tol=-1.).fit(x)
    elif name=='tol_nan':SpectralClustering(eigen_tol=np.nan).fit(x)
    elif name=='components_zero':SpectralClustering(n_components=0).fit(x)
    elif name=='weights':Pipeline([('spectral',SpectralClustering())]).fit(x,sample_weight=np.ones(len(x)))
    elif name=='predict':Pipeline([('spectral',SpectralClustering(n_clusters=3,random_state=42))]).fit(x).predict(x)
    elif name=='default_score':GridSearchCV(SpectralClustering(),{'n_clusters':[2,3]},cv=3).fit(x)
  except (ValueError,TypeError,AttributeError,IndexError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_spectral_cluster_search','reference_spectral_cluster_search','direct'),('compare_spectral_cluster_solvers','reference_spectral_cluster_solvers_driver','retained_solvers'),('compare_birch_global','reference_birch_global','retained_global'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)]
   if script=='compare_mean_shift_neighbors':command+=['--workers','2']
   run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  record=json.loads(target.read_bytes()) if target.exists() else {}
  if name=='retained_solvers':
   assert record['configurations']==169 and run.returncode==int(bool(record['failures']))
   for item in record['records']:
    if item['config']['kind'] not in {'singular','fallback'}:assert not item['differences'],item['case']
    assert set(item['differences'])<={'embedding','labels'},item['case']
    if item['source_error'] is None:
     replay=item['assignment_replay'];assert replay['rng_probe_exact'],item['case']
     assert replay['exact'] or (item['config']['assignment']==2 and replay['max_argmax_deficit']<=64*2.220446049250313e-16*replay['argmax_scale']),item['case']
  else:
   assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
   assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases','passed_groups','verification_complete','paired_rejections'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  if name=='retained_solvers':records[name].update(strict_source_failures=record['failures'],ordinary_cases_pass=True)
  if name=='direct':records[name].update(strict_source_difference_groups=len(record['differences']),numerical_diagnostic_cases=len(record['numerical_diagnostics']),unresolved_groups=len(record['unresolved_differences']))
  print(name,records[name],flush=True)
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_spectral_callback_memory.py'),'--executable',str(bins['test_spectral_cluster_search']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['verification_complete']
 records['callback_memory']=record
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-spectral-cluster-search-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed_with_recorded_differences',preserved_numeric_sources=dict(baseline=baseline,files=preserved,routines=['spectral_finish','spectral_finish_iterative']),profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('SpectralClustering callback/search validation PASS (retained singular-basis differences recorded); owned build removed',flush=True)

if __name__=='__main__':main()
