"""Validate CountSketch state/CSC support, retained transforms, memory and cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_count_sketch_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-count-sketch-state-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['compare_count_sketch_state','compare_polynomial_count_sketch','compare_kernel_feature_composition','check_minibatch_sparse_memory']
 frozen={str(p):sha(p) for p in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
 run([sys.executable,ROOT/'validation/compare_count_sketch_state.py','--executable',bins['reference_count_sketch_state'],'--report',OUT/'state.json'],'state')
 code='''import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'validation'))
import compare_polynomial_count_sketch as v
v.RESULTS=Path(sys.argv[1])
sys.argv=['compare_polynomial_count_sketch','--executable',sys.argv[2],'--report',sys.argv[3]]
v.main()
'''
 run([sys.executable,'-c',code,work/'retained_cases',bins['reference_polynomial_count_sketch_driver'],OUT/'retained.json'],'retained')
 run([sys.executable,ROOT/'validation/compare_kernel_feature_composition.py','--executable',bins['reference_kernel_feature_composition_driver'],'--results-dir',work/'composition_cases'],'composition')
 composition=json.loads((work/'composition_cases/report.json').read_text());assert composition['status']=='passed' and not composition['failures']
 (OUT/'composition.json').write_text(json.dumps(composition,indent=2)+'\n')
 import numpy as np
 from sklearn.kernel_approximation import PolynomialCountSketch
 from scipy.sparse import csr_matrix,csc_matrix
 guards=[]
 for seed in [-1,-9223372036854775808,4294967296,9223372036854775807]:
  for storage in [0,1,2]:
   a=np.ones((3,2));x=a if storage==0 else csr_matrix(a) if storage==1 else csc_matrix(a)
   try:PolynomialCountSketch(random_state=seed).fit(x)
   except ValueError as error:source_error=type(error).__name__
   else:raise AssertionError(('Source accepted invalid seed',seed,storage))
   p=subprocess.run([str(bins['count_sketch_state_invalid']),str(seed),str(storage)],capture_output=True,text=True,env=env)
   assert p.returncode and 'legacy RNG seed must fit uint32' in p.stdout+p.stderr,(seed,storage,p.stdout,p.stderr)
   guards.append(dict(seed=seed,storage=storage,source_error=source_error,passed=True))
 for storage in [3,4,5]:
  x=csc_matrix(np.ones((3,2)))
  try:
   if storage==3:x.data[0]=np.nan;PolynomialCountSketch().fit(x)
   elif storage==4:x.indices[0]=-1;x.check_format(full_check=True)
   else:x.indptr[0]=-1;x.check_format(full_check=True)
  except ValueError as error:source_error=type(error).__name__
  else:raise AssertionError(('Source accepted invalid CSC',storage))
  p=subprocess.run([str(bins['count_sketch_state_invalid']),'0',str(storage)],capture_output=True,text=True,env=env)
  assert p.returncode and 'fscikit-learn:' in p.stdout+p.stderr and 'Fortran runtime error' not in p.stdout+p.stderr,(storage,p.stdout,p.stderr)
  guards.append(dict(storage=storage,source_error=source_error,passed=True))
 (OUT/'guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 from check_minibatch_sparse_memory import peak_memory
 p=subprocess.Popen([str(bins['count_sketch_state_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=p.communicate();peak=peak_memory(p)
 assert p.returncode==0 and 'Large CSC mutable CountSketch: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=256,p=100000,k=17,degree=3,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_design_bytes=256*100000*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['count_sketch_state_memory_probe']))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 cases={str(p.relative_to(work)):dict(sha256=sha(p),bytes=p.stat().st_size) for folder in ['retained_cases','composition_cases'] for p in (work/folder).rglob('*') if p.is_file()}
 (OUT/'case_artifacts.json').write_text(json.dumps(cases,indent=2)+'\n')
 state=json.loads((OUT/'state.json').read_text());retained=json.loads((OUT/'retained.json').read_text())
 r=dict(status='validated_with_recorded_raw_differences' if state['difference_groups'] else 'passed',native_suites=package['tests'],state={key:state[key] for key in ['configurations','fitted_stages','groups','nonfinite_groups','difference_groups','difference_counts']},retained_checks=len(retained['checks']),composition_cases=len(composition['cases']),guards=len(guards),memory=memory,inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))

if __name__=='__main__':main()
