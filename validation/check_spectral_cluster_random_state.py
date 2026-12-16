"""Audit SpectralClustering borrowed streams and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_spectral_cluster_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 baseline='655da0b1';preserved={}
 for name in ['sklearn_spectral.f90','sklearn_kmeans_core.f90']:
  prior=subprocess.run(['git','show',baseline+':src/'+name],cwd=ROOT,capture_output=True,check=True).stdout
  path=ROOT/'src'/name;assert prior.replace(b'\r\n',b'\n')==path.read_bytes().replace(b'\r\n',b'\n')
  preserved[name]=sha(path)
 scripts=['check_spectral_cluster_random_state','compare_spectral_cluster_random_state','compare_spectral_cluster_search','compare_spectral_embedding_callback','compare_spectral_composition','check_spectral_callback_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import SpectralClustering
 from sklearn.pipeline import Pipeline
 guards={};records={}
 messages=dict(tol_negative='typed eigen_tol must be nonnegative',tol_nan='typed eigen_tol must be finite',components_zero='n_components must be positive',weights='does not accept sample_weight')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_spectral_cluster_search']),name],capture_output=True,text=True,env=env);output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(54,dtype=float).reshape(18,3)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='weights':Pipeline([('spectral',SpectralClustering())]).fit(x,sample_weight=np.ones(len(x)))
    else:SpectralClustering(**({'n_components':0} if name=='components_zero' else {'eigen_tol':np.nan if name=='tol_nan' else -1.})).fit(x)
  except (ValueError,TypeError,AttributeError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 for script,exe,name in [('compare_spectral_cluster_random_state','reference_spectral_cluster_random_state','direct'),('compare_spectral_cluster_search','reference_spectral_cluster_search','retained_clustering'),('compare_spectral_embedding_callback','reference_spectral_embedding_callback','retained_embedding')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w')as log:run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes());assert not record.get('unresolved_differences',[])
  records[name]={k:record[k]for k in ['status','configurations','fits','groups','input_sha256','native_output_sha256']if k in record}
  if name=='direct':
   assert record['configurations']==384 and record['fits']==1152 and not record['differences']
   records[name].update(label_permutations=len(record['label_permutations']),raw_embedding_differences=len(record['raw_embedding_differences']))
  elif name=='retained_clustering':
   assert len(record['differences'])==69 and len(record['numerical_diagnostics'])==69
   records[name].update(strict_difference_groups=69,numerical_diagnostics=69)
  else:records[name].update(raw_sign_difference_groups=len(record['differences']),sign_diagnostics=len(record['sign_diagnostics']))
  print(name,records[name],flush=True)
 target=OUT/'retained_composition'
 with (OUT/'retained_composition.log').open('w')as log:run=subprocess.run([sys.executable,str(ROOT/'validation/compare_spectral_composition.py'),'--executable',str(bins['reference_spectral_composition_driver']),'--results-dir',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'retained_composition.log').read_text(errors='replace')[-3500:]
 record=json.loads((target/'report.json').read_bytes());assert record['status']=='passed' and not record['failures']
 records['retained_composition']=dict(status=record['status'],cases=len(record['cases']))
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:run=subprocess.run([sys.executable,str(ROOT/'validation/check_spectral_callback_memory.py'),'--executable',str(bins['test_spectral_cluster_search']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 records['callback_memory']=json.loads(memory.read_bytes());assert records['callback_memory']['verification_complete']
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-spectral-cluster-random-state-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed_with_recorded_differences',preserved_numeric_sources=dict(baseline=baseline,files=preserved),profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('SpectralClustering borrowed random states PASS (retained disconnected-graph differences recorded); owned build removed',flush=True)

if __name__=='__main__':main()
