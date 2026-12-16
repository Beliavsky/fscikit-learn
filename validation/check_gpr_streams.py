"""Checked GPR stream workflows, retained Gaussian sampling oracle and owned cleanup."""
from pathlib import Path
import json,os,re,shutil,stat,subprocess,sys,tempfile
import build_gpr_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items());bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_gpr_streams','compare_gpr_streams','compare_gp_sampling','compare_function_transformer','compare_gp_kernels','compare_gpr_advanced']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 before=subprocess.run(['git','show','76d0661d:src/sklearn_gaussian_process.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n');after=(ROOT/'src/sklearn_gaussian_process.f90').read_text()
 kernels=['numpy_sum','configured_kernel','noise_variance','covariance','likelihood_value','optimize_one','output_count','gp_predict_multi','gp_predict','base_covariance','gp_predict_cov_multi','gp_predict_cov','gp_predict_std_multi','gp_predict_std','gp_likelihood','score_values','gp_score_vector','gp_score_matrix']
 def routine(text,name):
  match=re.search(r'^  (?:(?:recursive|elemental) )?(?:(?:real\(dp\)|integer) )?(?:function|subroutine) '+name+r'\([^\n]*\n.*?^  end (?:function|subroutine)',text,re.M|re.S);assert match,name;return match[0]
 for name in kernels:assert routine(before,name)==routine(after,name),name
 old=routine(before,'gp_sample_y_multi');new=routine(after,'sample_multi_core');assert old[old.index('    do k=1,q'):]==new[new.index('    do k=1,q'):]
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-3500:]);print(label,'PASS',flush=True)
 guard=subprocess.run([str(bins['test_gpr_streams']),'negative_seed'],env=env,capture_output=True,text=True)
 assert guard.returncode==1 and 'GP random_state must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
 run([sys.executable,str(ROOT/'validation/compare_gpr_streams.py'),'--executable',str(bins['reference_gpr_streams']),'--report',str(OUT/'direct.json')],'direct')
 direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed'
 base=OUT/'retained';(base/'validation').mkdir(parents=True,exist_ok=True)
 wrapper="import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import compare_gp_sampling as m;m.ROOT=Path(sys.argv[2]);sys.argv=[sys.argv[0],'--executable',sys.argv[3]];m.main()"
 run([sys.executable,'-c',wrapper,str(ROOT/'validation'),str(base),str(bins['reference_gp_sampling_driver'])],'retained_sampling')
 retained=json.loads((base/'validation/results/gp_sampling_checked.json').read_bytes());rejections=json.loads((base/'validation/results/gp_sampling_invalid_checked.json').read_bytes())
 assert all(c['passed'] for c in retained['checks']) and all(c['passed'] for c in rejections['checks'])
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items());assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 work=Path(package['workspace']).absolute();assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gpr-streams-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);loose=0
 for name in ['direct.in','direct.out']:
  p=OUT/name
  if p.exists():
   assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose+=p.stat().st_size;p.unlink()
 report=dict(status='passed_with_documented_SVD_and_optimizer_adaptations',native_suites=cfg.TESTS,direct={k:v for k,v in direct.items() if k!='records'},retained=dict(fixtures=retained['fixtures'],moment_fixtures=retained['moment_fixtures'],groups=len(retained['checks']),rejections=len(rejections['checks']),max_absolute_errors=retained['max_absolute_errors'],source_shape_bugs=retained['source_shape_bugs'],orientation_contract=retained['orientation_contract']),unchanged_kernels=kernels,baseline='76d0661d',unchanged_sampling_draw_loop=True,inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('GPR streams validated; owned temporary build removed',flush=True)
if __name__=='__main__':main()
