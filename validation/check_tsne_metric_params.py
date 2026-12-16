"""Validate typed t-SNE metric parameters and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_tsne_metric_params as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 # Callback adapters leave the probability/optimization kernels unchanged.
 baseline='cffb5c1f';preserved={}
 for name in ['sklearn_tsne_core.f90','sklearn_tsne_bh.f90','sklearn_pairwise_distances.f90','sklearn_neighbors.f90']:
  path=ROOT/'src'/name;prior=subprocess.run(['git','show',baseline+':src/'+name],cwd=ROOT,capture_output=True,check=True).stdout
  assert prior.replace(b'\r\n',b'\n')==path.read_bytes().replace(b'\r\n',b'\n'),name
  preserved[name]=sha(path)
 scripts=['check_tsne_metric_params','compare_tsne_metric_params','compare_tsne_random_state','compare_tsne_callback','compare_tsne_composition','check_tsne_metric_params_memory','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.manifold import TSNE
 from sklearn.pipeline import Pipeline
 guards={}
 messages=dict(negative='callback distances must be nonnegative',nonfinite='callback distances must be finite',seed='t-SNE random_state must be nonnegative',weights='manifold estimator fit does not accept sample_weight',transform='no transform')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_tsne_callback']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(54,dtype=float).reshape(18,3)
  options=dict(n_components=2,perplexity=2.5,init='random',random_state=42,max_iter=300,early_exaggeration=1.,learning_rate=.1,min_grad_norm=1.)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='negative':TSNE(metric=lambda a,b:-.5,method='exact',**options).fit(x)
    elif name=='nonfinite':TSNE(metric=lambda a,b:np.nan,method='exact',**options).fit(x)
    elif name=='seed':options['random_state']=-1;TSNE(metric=lambda a,b:(_ for _ in ()).throw(RuntimeError('callback before seed validation')),**options).fit(x)
    elif name=='weights':Pipeline([('tsne',TSNE(**options))]).fit_transform(x,sample_weight=np.ones(len(x)))
    elif name=='transform':Pipeline([('tsne',TSNE(**options))]).fit(x).transform(x)
  except (ValueError,TypeError,AttributeError,IndexError,AssertionError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_tsne_metric_params','reference_tsne_metric_params','direct'),('compare_tsne_random_state','reference_tsne_random_state','retained_rng'),('compare_tsne_callback','reference_tsne_callback','retained_callback'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)]
   run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','fits','full_trajectory_cases','full_trajectory_fits','accepted_configurations','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases','passed_groups','verification_complete','paired_rejections'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  if name=='direct':assert record['configurations']==140 and not record['differences']
  if name=='retained_rng':assert record['configurations']==384 and not record['differences']
  print(name,records[name],flush=True)
 target=OUT/'retained_composition'
 with (OUT/'retained_composition.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/compare_tsne_composition.py'),'--executable',str(bins['reference_tsne_composition_driver']),'--results-dir',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'retained_composition.log').read_text(errors='replace')[-3500:]
 record=json.loads((target/'report.json').read_bytes());assert record['status']=='passed' and not record['failures']
 records['retained_composition']=dict(cases=len(record['cases']),status=record['status'])
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_tsne_metric_params_memory.py'),'--executable',str(bins['test_tsne_metric_params']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['verification_complete']
 records['callback_memory']=record
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-tsne-metric-params-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',preserved_optimization_sources=dict(baseline=baseline,files=preserved),profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('t-SNE typed metric parameters and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
