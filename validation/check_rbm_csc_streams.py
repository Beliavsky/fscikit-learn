"""RBM CSC and explicit/cached streams, retained IEEE oracles and owned cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile,re
import build_rbm_csc_streams as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 prior=subprocess.run(['git','show','5c3c2013:src/sklearn_rbm.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n');current=(ROOT/'src/sklearn_rbm.f90').read_text()
 kernels=['rbm_expit','dense_product','initialize','hidden_mean','visible_mean','binary_sample','update','softplus','hidden_mean_sparse','free_energy_sparse','corrupt_sparse','free_energy']
 def routine(text,name):
  pattern=r'(^  (?:(?:elemental|recursive) )?(?:real\(dp\) )?(?:function|subroutine) '+name+r'\([^\n]*\n.*?^  end (?:function|subroutine))'
  m=re.search(pattern,text,re.M|re.S);assert m,name;return m[1]
 for name in kernels:assert routine(prior,name)==routine(current,name),name
 scripts=['check_rbm_csc_streams','compare_rbm_csc_streams','compare_rbm','check_rbm_sparse','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(script,exe,name,extra=()):
  with (OUT/(name+'.log')).open('w') as log:process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(name+'.json')),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  print(name,'PASS',flush=True);return json.loads((OUT/(name+'.json')).read_bytes())
 guard=subprocess.run([str(bins['test_rbm_csc_streams']),'negative_seed'],cwd=ROOT,env=env,text=True,capture_output=True)
 assert guard.returncode==1 and 'RBM random_state must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
 direct=run('compare_rbm_csc_streams','reference_rbm_csc_streams','direct')
 retained=[]
 for layout in ['dense','canonical','reverse','duplicates','zeros','cancellation']:
  extra=['--boundary-cases','--diagnostic']
  if layout!='dense':extra+=['--sparse-input','--mixed-input','--layout',layout]
  r=run('compare_rbm','reference_rbm_driver','retained_'+layout,extra)
  assert r['completed'] and all(c['passed'] for c in r['same_state_replays'])
  retained.append(dict(layout=layout,sequences=r['sequences'],groups=len(r['checks']),direct_mismatches=len(r['direct_mismatches']),same_state_replays=len(r['same_state_replays'])))
 guards=run('check_rbm_sparse','test_rbm_sparse','retained_guards');assert guards['passed']
 process=subprocess.Popen([str(bins['test_rbm_csc_streams']),'memory'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 stdout,stderr=process.communicate();peak=peak_memory(process)
 assert process.returncode==0 and 0<peak<128*1024**2 and 'Large CSC RBM memory case: PASS' in stdout,(stdout,stderr,peak)
 memory=dict(n_samples=4096,n_features=100000,n_components=3,peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_design_bytes=4096*100000*8,stdout=stdout,stderr=stderr)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==meta['sha256'] for p,meta in package['binaries'].items())
 work=Path(package['workspace']).absolute();assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-rbm-csc-streams-')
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
 report=dict(status='passed_with_recorded_IEEE_differences' if any(r['direct_mismatches'] for r in retained) else 'passed',native_suites=cfg.TESTS,direct={k:v for k,v in direct.items() if k not in ['records','failures']},retained=retained,guards=guards,memory=memory,kernels_unchanged_from='5c3c2013',preserved_kernels=kernels,inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('CSC RBM and constructor/sampling streams validated; owned build removed',flush=True)
if __name__=='__main__':main()
