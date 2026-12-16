"""Validate callable hierarchy connectivity and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_mean_shift_constructor as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_mean_shift_constructor','compare_mean_shift_constructor','compare_mean_shift_neighbors','check_mean_shift_memory','compare_birch_global','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import MeanShift
 from sklearn.pipeline import Pipeline,FeatureUnion
 from sklearn.model_selection import GridSearchCV
 from scipy.sparse import csr_matrix
 guards={}
 messages=dict(seed_width='X and y sample counts differ',empty='X must be nonempty',far='no point within MeanShift bandwidth',sparse='MeanShift requires dense feature input',weights='MeanShift fit does not accept sample_weight',transform='transform',union='unsupported transformer',zero='typed bandwidth must be positive or None',nan_bandwidth='typed bandwidth must be finite',default_score='no default target-free score')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_mean_shift_constructor']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(48,dtype=float).reshape(24,2)
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if name=='seed_width':MeanShift(bandwidth=.45,seeds=np.zeros((2,1))).fit(x)
    elif name=='empty':MeanShift(bandwidth=.45,seeds=np.empty((0,2))).fit(x)
    elif name=='far':MeanShift(bandwidth=.45,seeds=np.full((2,2),1000.)).fit(x)
    elif name=='sparse':Pipeline([('mean',MeanShift(bandwidth=.45))]).fit(csr_matrix(x))
    elif name=='weights':Pipeline([('mean',MeanShift(bandwidth=.45))]).fit(x,sample_weight=np.ones(len(x)))
    elif name=='transform':Pipeline([('mean',MeanShift(bandwidth=.45))]).fit(x).transform(x)
    elif name=='union':FeatureUnion([('mean',MeanShift(bandwidth=.45))]).fit_transform(x)
    elif name=='zero':MeanShift(bandwidth=0).fit(x)
    elif name=='nan_bandwidth':MeanShift(bandwidth=np.nan).fit(x)
    elif name=='default_score':GridSearchCV(MeanShift(bandwidth=.45),{'bandwidth':[.45,1.]},cv=3).fit(x)
  except (ValueError,TypeError,AttributeError,IndexError)as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:raise AssertionError(('Source accepted invalid controls',name))
 records={}
 for script,exe,name in [('compare_mean_shift_constructor','reference_mean_shift_constructor','direct'),('compare_mean_shift_neighbors','reference_mean_shift_neighbors_driver','retained_neighbors'),('compare_birch_global','reference_birch_global','retained_global'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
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
  run=subprocess.run([sys.executable,str(ROOT/'validation/check_mean_shift_memory.py'),'--executable',str(bins['reference_mean_shift_neighbors_driver']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 record=json.loads(memory.read_bytes());assert record['passed']
 records['retained_mode_memory']={k:record[k]for k in ['passed','peak_working_set_bytes','limit_bytes','samples','features','distinct_modes','quadratic_distance_bytes']}
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-mean-shift-constructor-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('MeanShift constructors and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
