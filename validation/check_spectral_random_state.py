"""Validate SpectralEmbedding borrowed random states and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_spectral_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 # Preserve the numeric spectral routines while extending estimator dispatch.
 import re
 baseline='c8e51efd'
 prior=subprocess.run(['git','show',baseline+':src/sklearn_spectral.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode()
 current=(ROOT/'src/sklearn_spectral.f90').read_text()
 pattern=r'(?ms)^  function spectral_vectors_from_affinity\(.*?^  end function'
 assert re.search(pattern,prior).group()==re.search(pattern,current).group()
 scripts=['check_spectral_random_state','compare_spectral_random_state','compare_spectral_embedding_callback','compare_spectral_composition','compare_spectral_cluster_search','check_spectral_embedding_callback_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.manifold import SpectralEmbedding
 from sklearn.pipeline import Pipeline,FeatureUnion
 from scipy.sparse import csr_matrix
 guards={}
 messages=dict(seed='spectral random_state must be nonnegative',empty='callback affinity must be nonempty',square='spectral affinity must be square',sparse_bound='sparse spectral ARPACK cannot select',weights='manifold estimator fit does not accept sample_weight',transform='no transform',union='unsupported transformer')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_spectral_embedding_callback']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(54,dtype=float).reshape(18,3)
  callback=lambda x:np.eye(len(x))+.2
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='seed':SpectralEmbedding(affinity=lambda x:(_ for _ in ()).throw(AssertionError('callback invoked before seed validation')),random_state=-1).fit(x)
    elif name=='empty':SpectralEmbedding(affinity=lambda x:np.empty((0,0)),random_state=42).fit(x)
    elif name=='square':SpectralEmbedding(affinity=lambda x:np.ones((5,4)),random_state=42).fit(x)
    elif name=='sparse_bound':SpectralEmbedding(affinity=lambda x:csr_matrix(np.eye(5)+.2),n_components=4,random_state=42).fit(x)
    elif name=='weights':Pipeline([('embedding',SpectralEmbedding(affinity=callback))]).fit_transform(x,sample_weight=np.ones(len(x)))
    elif name=='transform':Pipeline([('embedding',SpectralEmbedding(affinity=callback,random_state=42))]).fit(x).transform(x)
    elif name=='union':FeatureUnion([('embedding',SpectralEmbedding(affinity=callback))]).fit_transform(x)
  except (ValueError,TypeError,AttributeError,IndexError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_spectral_random_state','reference_spectral_random_state','direct'),('compare_spectral_embedding_callback','reference_spectral_embedding_callback','retained_callback'),('compare_spectral_cluster_search','reference_spectral_cluster_search','retained_clustering')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)]
   run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','fits','negative_controls','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases','passed_groups','verification_complete','paired_rejections'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  if name=='direct':
   assert record['configurations']==160 and record['fits']==456 and record['matching_rejections']==8 and not record['differences']
   records[name]['raw_coordinate_differing_fits']=len(record['raw_coordinate_differences'])
   records[name]['certified_basis_differing_fits']=len(record['basis_differences'])
  if name=='retained_callback':
   assert not record['unresolved_differences']
   records[name].update(raw_sign_difference_groups=len(record['differences']),sign_diagnostic_cases=len(record['sign_diagnostics']))
  if name=='retained_clustering':
   assert len(record['differences'])==69 and len(record['numerical_diagnostics'])==69 and not record['unresolved_differences']
   records[name].update(strict_source_difference_groups=69,numerical_diagnostic_cases=69)
  print(name,records[name],flush=True)
 # Retained terminal embedding graphs use their existing results-dir protocol.
 target=OUT/'retained_composition'
 with (OUT/'retained_composition.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/compare_spectral_composition.py'),'--executable',str(bins['reference_spectral_composition_driver']),'--results-dir',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'retained_composition.log').read_text(errors='replace')[-3500:]
 record=json.loads((target/'report.json').read_bytes());assert record['status']=='passed' and not record['failures']
 records['retained_composition']=dict(cases=len(record['cases']),status=record['status'])
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_spectral_embedding_callback_memory.py'),'--executable',str(bins['test_spectral_embedding_callback']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['verification_complete']
 records['callback_memory']=record
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-spectral-random-state-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed_with_recorded_differences',preserved_eigensolver_baseline=baseline,profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('SpectralEmbedding borrowed random states PASS (retained disconnected-graph differences recorded); owned build removed',flush=True)

if __name__=='__main__':main()
