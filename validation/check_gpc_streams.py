"""GPC borrowed stream/clone comparison, retained oracles and owned cleanup."""
from pathlib import Path
import json,os,re,shutil,stat,subprocess,sys,tempfile
import build_gpc_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items());bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_gpc_streams','compare_gpc_streams','compare_gp_classification','compare_gpc_advanced','compare_gpc_ovo','compare_function_transformer','compare_gp_kernels','compare_gpr_advanced']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 before=subprocess.run(['git','show','0f85c183:src/sklearn_gp_classification.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n');after=(ROOT/'src/sklearn_gp_classification.f90').read_text()
 kernels=['numpy_sum','configured_kernel','posterior_mode','laplace_value','optimize_one','check_query','gpc_cross','head_probability','gpc_proba','gpc_predict','gpc_score','gpc_likelihood_cached','gpc_likelihood_theta']
 def routine(text,name):
  match=re.search(r'^  (?:(?:recursive|elemental) )?(?:(?:real\(dp\)|integer) )?(?:function|subroutine) '+name+r'\([^\n]*\n.*?^  end (?:function|subroutine)',text,re.M|re.S);assert match,name;return match[0]
 for name in kernels:assert routine(before,name)==routine(after,name),name
 old=routine(before,'optimize_channel');new=routine(after,'optimize_channel');assert old[old.index('    do run='):]==new[new.index('    do run='):]
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-3500:]);print(label,'PASS',flush=True)
 guard=subprocess.run([str(bins['test_gpc_streams']),'negative_seed'],env=env,capture_output=True,text=True)
 assert guard.returncode==1 and 'GPC random_state must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
 run([sys.executable,str(ROOT/'validation/compare_gpc_streams.py'),'--executable',str(bins['reference_gpc_streams']),'--report',str(OUT/'direct.json')],'direct')
 direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status'] in ['passed','passed_with_certified_ties'] and not direct['failures']
 retained=[]
 for module,exe,report_name in [('compare_gp_classification','reference_gp_classification_driver','gp_classification'),('compare_gpc_advanced','reference_gpc_advanced_driver','gpc_advanced'),('compare_gpc_ovo','reference_gpc_ovo_driver','gpc_ovo')]:
  base=OUT/module;(base/'validation/results').mkdir(parents=True,exist_ok=True)
  wrapper="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import importlib;m=importlib.import_module(sys.argv[2]);m.ROOT=Path(sys.argv[3]);m.RESULTS=m.ROOT/'validation/results';sys.argv=[sys.argv[0],'--executable',sys.argv[4]]+(['--diagnostic'] if sys.argv[2]=='compare_gpc_ovo' else []);m.main()"
  run([sys.executable,'-c',wrapper,str(ROOT/'validation'),module,str(base),str(bins[exe])],module)
  r=json.loads((base/'validation/results'/(report_name+'_checked.json')).read_bytes());assert all(c['passed'] for c in r['checks'])
  rejects=base/'validation/results'/(report_name+'_invalid_checked.json');invalid=json.loads(rejects.read_bytes()) if rejects.exists() else dict(checks=[]);assert all(c['passed'] for c in invalid['checks'])
  retained.append(dict(oracle=module,fixtures=r.get('fixtures',24),groups=len(r['checks']),rejections=len(invalid['checks']),optimizations=len(r.get('optimizations',[])),trajectory_differences=r.get('trajectory_differences',[]),restart_checks=len(r['restart_comparisons']) if isinstance(r.get('restart_comparisons'),list) else r.get('restart_comparisons',0)))
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items());assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 work=Path(package['workspace']).absolute();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gpc-streams-')
 assert not work.exists() and package['workspace_cleanup']['removed']
 count=package['workspace_cleanup']['files'];total=package['workspace_cleanup']['logical_bytes'];loose=0
 for name in ['direct.in','direct.out','probe.in','probe.out']:
  p=OUT/name
  if p.exists():
   assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose+=p.stat().st_size;p.unlink()
 binary_count=binary_bytes=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  binary_count+=1;binary_bytes+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 report=dict(status='passed_with_recorded_numerical_differences' if direct['ties'] or any(r['trajectory_differences'] for r in retained) else 'passed',native_suites=cfg.TESTS,direct={k:v for k,v in direct.items() if k!='records'},retained=retained,unchanged_kernels=kernels,baseline='0f85c183',unchanged_restart_loop=True,inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose,removed_checked_executables=dict(files=binary_count,logical_bytes=binary_bytes),earlier_disk_recovery=json.loads((OUT/'disk_recovery_cleanup.json').read_bytes()) if (OUT/'disk_recovery_cleanup.json').exists() else None),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('GPC streams validated; owned temporary build removed',flush=True)
if __name__=='__main__':main()
