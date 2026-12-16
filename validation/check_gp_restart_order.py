"""Validate initial GP optimizer ordering, retained stream contracts and cleanup."""
from pathlib import Path
import json,os,stat,subprocess,sys
import build_gp_restart_order as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items());bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_gp_restart_order','compare_gp_restart_order','compare_gpr_streams','compare_gpc_streams']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 # Exact whole-module transformation proves no optimizer/numerical arithmetic edits.
 for name,prefix in [('sklearn_gaussian_process','GP'),('sklearn_gp_classification','GPC')]:
  old=subprocess.run(['git','show','4f4ade3a:src/'+name+'.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
  guard="    if(self%n_restarts_optimizer>0) call require(all(ieee_is_finite(bounds)), &\n      'GP optimizer restarts require finite bounds')" if prefix=='GP' else "    if(self%n_restarts_optimizer>0) call require(all(ieee_is_finite(bounds)),'GPC optimizer restarts require finite bounds')"
  assert old.count(guard)==1
  transformed=old.replace(guard+'\n','').replace('      if(run>1) then\n',"      if(run>1) then\n        ! sklearn completes the initial optimization before validating restart bounds.\n        if(run==2)call require(all(ieee_is_finite(bounds)),'"+prefix+" optimizer restarts require finite bounds')\n")
  assert transformed==(ROOT/'src'/(name+'.f90')).read_text(),name
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 results={}
 for module,exe,label in [('compare_gp_restart_order','reference_gp_restart_order','ordering'),('compare_gpr_streams','reference_gpr_streams','gpr_streams'),('compare_gpc_streams','reference_gpc_streams','gpc_streams')]:
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run([sys.executable,str(ROOT/'validation'/(module+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
  result=json.loads((OUT/(label+'.json')).read_bytes());assert result['status'] in ['passed','passed_with_certified_ties'] and not result['failures'];results[label]={k:v for k,v in result.items() if k!='records'};print(label,'PASS',flush=True)
 ordering=json.loads((OUT/'ordering.json').read_bytes())
 failed_callbacks=[r for r in ordering['records'] if r['source_error'] and r['config']['opt']==1]
 assert failed_callbacks and all(r['source_calls']==1 for r in failed_callbacks)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items());assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 count=total=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir();loose=0
 for label in results:
  for suffix in ['.in','.out']:
   p=OUT/(label+suffix)
   if p.exists():assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 report=dict(status='passed_with_retained_boundary_label_qualifications' if results['gpc_streams']['ties'] else 'passed',native_suites=cfg.TESTS,results=results,failed_callback_cases=len(failed_callbacks),whole_module_guard_only_change_from='4f4ade3a',inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('GP restart ordering validated; checked executables removed',flush=True)
if __name__=='__main__':main()
