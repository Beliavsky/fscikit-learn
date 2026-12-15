"""Validate DBSCAN metric consumers, retain evidence, remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_dbscan_metrics as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_dbscan_metrics','compare_dbscan_metrics','compare_dbscan','compare_density_search','density_search_reference','compare_neighbor_graph_search','neighbor_graph_search_reference']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={}
 for name,message in [('p_none','Minkowski p=None requires metric_params p'),('kd_callback','KDTree does not support callable metrics'),('callback_keywords','DBSCAN callback keyword parameters')]:
  run=subprocess.run([str(bins['test_dbscan_metrics']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
 records={}
 for script,exe,name in [('compare_dbscan_metrics','reference_dbscan_metrics','direct'),('compare_dbscan','reference_dbscan_driver','retained_dbscan'),('compare_density_search','reference_density_search','retained_density_search'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_graph_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-2500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failed_configurations',0) and not record.get('failures',[])
  records[name]={k:record[k] for k in ['configurations','source_successes','source_rejections','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256'] if k in record}
  print(name,records[name],flush=True)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-dbscan-metrics-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('DBSCAN metric comparisons and retained searches PASS; owned build removed',flush=True)

if __name__=='__main__':main()
