"""Check signed eigensolver, retained KernelPCA behavior, memory and cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_randomized_eigsh as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-eigsh-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['compare_randomized_eigsh','compare_kernel_randomized','compare_kernel_sparse','check_minibatch_sparse_memory']
 frozen={str(p):sha(p) for p in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1');os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3000:])
 for script,driver,label in [('compare_randomized_eigsh','reference_randomized_eigsh','raw'),('compare_kernel_randomized','reference_kernel_randomized_driver','kernel_randomized'),('compare_kernel_sparse','reference_kernel_sparse_driver','kernel_sparse')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--report',OUT/(label+'.json')],label)
 import numpy as np
 from sklearn.utils.extmath import _randomized_eigsh
 guards=[]
 for case in ['value','unknown','padding','rectangle','components','iterations','oversamples','normalizer','seed']:
  kwargs=dict(n_components=1,random_state=42);x=np.eye(3)
  if case in ['value','unknown','padding']:kwargs['selection']={'value':'value','unknown':'unknown','padding':'module '}[case]
  if case=='rectangle':x=x[:,:2]
  if case=='components':kwargs['n_components']=0
  if case=='iterations':kwargs['n_iter']=-1
  if case=='oversamples':kwargs['n_oversamples']=-1
  if case=='normalizer':kwargs['power_iteration_normalizer']='bad'
  if case=='seed':kwargs['random_state']=-1
  try:_randomized_eigsh(x,**kwargs)
  except (ValueError,NotImplementedError) as exc:source_error=type(exc).__name__
  else:raise AssertionError((case,'Source accepted'))
  p=subprocess.run([str(bins['randomized_eigsh_invalid']),case],capture_output=True,text=True,env=env)
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout+p.stderr,(case,p.stdout,p.stderr)
  guards.append(dict(case=case,passed=True,source_error=source_error,stdout=p.stdout,stderr=p.stderr))
 (OUT/'guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['randomized_eigsh_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=proc.communicate();peak=peak_memory(proc)
 assert proc.returncode==0 and 'Large sparse randomized eigensolver: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=50000,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_bytes=50000**2*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['randomized_eigsh_memory_probe']))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 raw=json.loads((OUT/'raw.json').read_text())
 r=dict(status='validated_with_recorded_source_differences' if raw['difference_groups'] else 'passed',native_suites=package['tests'],configurations=raw['configurations'],groups=raw['groups'],raw_difference_groups=raw['difference_groups'],guards=len(guards),memory=memory,inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))

if __name__=='__main__':main()
