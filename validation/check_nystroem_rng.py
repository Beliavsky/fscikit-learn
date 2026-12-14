"""Raw old/new Nystroem, unchanged retained certificates and sparse memory."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_nystroem_rng as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 p=json.loads((OUT/'package_report.json').read_text());assert p['status']=='passed' and p['tests']==cfg.TESTS
 assert all(sha(path)==h for path,h in p['inputs'].items())
 work=Path(p['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-nystroem-rng-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(path).stem:Path(path) for path in p['binaries']};old={Path(path).stem:Path(path) for path in p['baseline']['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 scripts=['compare_nystroem_rng','compare_nystroem_degree','compare_nystroem_lapack','compare_nystroem','compare_nystroem_csr','compare_csr_projections','check_minibatch_sparse_memory']
 frozen={str(path):sha(path) for path in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode==0,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
 run([sys.executable,ROOT/'validation/compare_nystroem_rng.py','--executable',bins['reference_nystroem_rng'],'--report',OUT/'rng.json'],'rng')
 run([sys.executable,ROOT/'validation/compare_nystroem_degree.py','--executable',bins['reference_nystroem_degree'],'--report',OUT/'degree.json'],'degree')
 run([sys.executable,ROOT/'validation/compare_nystroem_lapack.py','--dense',bins['reference_nystroem_driver'],'--csr',bins['reference_nystroem_csr_driver'],'--baseline-dense',old['reference_nystroem_driver'],'--baseline-csr',old['reference_nystroem_csr_driver'],'--report',OUT/'raw.json'],'raw')
 for script,driver,label in [('compare_nystroem','reference_nystroem_driver','retained_dense'),('compare_nystroem_csr','reference_nystroem_csr_driver','retained_csr')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--profile','checked','--report',OUT/(label+'.json')],label)
 import warnings
 import numpy as np
 from sklearn.kernel_approximation import Nystroem
 from scipy.sparse import csr_matrix
 guards=[]
 for seed in [-1,-9223372036854775808,4294967296,9223372036854775807]:
  for storage in [0,1]:
   x=np.ones((3,2))
   try:
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');Nystroem(random_state=seed).fit(csr_matrix(x) if storage else x)
   except ValueError as error:source_error=type(error).__name__
   else:raise AssertionError(('Source accepted invalid seed',seed,storage))
   native=subprocess.run([str(bins['nystroem_rng_invalid']),str(seed),str(storage)],capture_output=True,text=True,env=env)
   assert native.returncode and 'legacy RNG seed must fit uint32' in native.stdout+native.stderr,(seed,storage,native.stdout,native.stderr)
   assert 'SIGFPE' not in native.stdout+native.stderr and 'Fortran runtime error' not in native.stdout+native.stderr
   guards.append(dict(seed=seed,storage=storage,source_error=source_error,passed=True))
 (OUT/'seed_guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['nystroem_lapack_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=proc.communicate();peak=peak_memory(proc)
 assert proc.returncode==0 and 'Large sparse Nystroem LAPACK normalization: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=256,p=100000,k=24,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_design_bytes=256*100000*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['nystroem_lapack_memory_probe']))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(path)==h for path,h in dict(p['inputs'],**frozen).items())
 raw=json.loads((OUT/'raw.json').read_text());degree=json.loads((OUT/'degree.json').read_text());rng=json.loads((OUT/'rng.json').read_text());r=dict(rng={key:rng[key] for key in ['configurations','fitted_stages','groups','difference_groups','difference_counts']},seed_guards=len(guards),degree={key:degree[key] for key in ['configurations','accepted','rejected','groups','nonfinite_groups','difference_groups','difference_counts']},status='validated_with_recorded_raw_differences',native_suites=p['tests'],raw_summary={key:{field:value[field] for field in ['configurations','groups','difference_groups','difference_counts']} for key,value in raw['records'].items()},changes=raw['changes'],memory=memory,inputs=frozen,evidence={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('*') if path.is_file() and path.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   path=Path(base)/name;info=path.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({key:value for key,value in r.items() if key not in ['inputs','evidence','changes']},indent=2))

if __name__=='__main__':main()
