"""Checked gesvd API/backend, retained defaults, bounded memory and cleanup."""
from pathlib import Path
import ctypes,json,os,shutil,stat,subprocess,sys,tempfile,warnings
import build_svd_driver as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-svd-driver-')
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1');os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 scripts=['compare_svd_driver_backend','compare_svd_driver','compare_randomized_svd_public','check_randomized_svd_public_invalid','check_randomized_svd_public_memory','check_minibatch_sparse_memory','compare_pca_solvers','compare_truncated_sparse']
 validators=[Path(__file__),ROOT/'validation/import_gesvd_lapack.py',ROOT/'validation/import_svd_lapack.py',ROOT/'vendor/lapack-svd/GESVD-PROVENANCE.json',*[ROOT/'validation'/(s+'.py') for s in scripts]]
 frozen={str(p):sha(p) for p in validators}
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 run([sys.executable,ROOT/'validation/compare_svd_driver_backend.py','--executable',bins['reference_svd_driver_backend'],'--report',OUT/'backend.json'],'backend')
 for driver in ['gesdd','gesvd']:
  run([sys.executable,ROOT/'validation/compare_svd_driver.py','--executable',bins['reference_randomized_svd_driver'],'--driver',driver,'--report',OUT/(driver+'.json')],driver)
 run([sys.executable,ROOT/'validation/compare_randomized_svd_public.py','--executable',bins['reference_randomized_svd_public_driver'],'--profile','checked','--report',OUT/'retained.json'],'retained')
 run([sys.executable,ROOT/'validation/check_randomized_svd_public_invalid.py','--executable',bins['randomized_svd_public_invalid_driver'],'--report',OUT/'retained_guards.json'],'retained_guards')
 import numpy as np
 from scipy.linalg import svd
 from sklearn.utils.extmath import randomized_svd
 guards=[]
 for label,driver in [('driver','unknown'),('case','GESVD'),('padding','gesvd '),('empty','bad'),('internal','bad')]:
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    if label=='internal':svd(np.ones((2,2)),lapack_driver=driver)
    else:randomized_svd(np.empty((0,2)) if label=='empty' else np.ones((2,2)),1,svd_lapack_driver=driver,flip_sign=False)
  except ValueError as error:source_error=type(error).__name__
  else:raise AssertionError((label,'Source accepted'))
  p=subprocess.run([str(bins['randomized_svd_driver_invalid']),label],capture_output=True,text=True,env=env)
  message='unsupported economy SVD LAPACK driver' if label=='internal' else 'unsupported randomized SVD LAPACK driver'
  assert p.returncode!=0 and message in p.stdout+p.stderr,(label,p.stdout,p.stderr)
  guards.append(dict(case=label,passed=True,source_error=source_error,native_diagnostic=message))
 (OUT/'guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 for driver,probe in [('gesdd','randomized_svd_public_sparse_memory_probe'),('gesvd','randomized_svd_gesvd_memory_probe')]:
  run([sys.executable,ROOT/'validation/check_randomized_svd_public_memory.py','--executable',bins[probe],'--report',OUT/(driver+'_csr_memory.json')],driver+'_csr_memory')
 run([sys.executable,ROOT/'validation/compare_pca_solvers.py','--executable',bins['reference_pca_solvers_driver'],'--profile','checked','--results-dir',OUT/'pca'],'pca')
 run([sys.executable,ROOT/'validation/compare_truncated_sparse.py','--executable',bins['reference_truncated_sparse_driver'],'--report',OUT/'truncated.json'],'truncated')
 from check_minibatch_sparse_memory import peak_memory
 wide=[]
 for driver in ['gesdd','gesvd']:
  for transpose in [False,True]:
   x=np.random.RandomState(712).normal(size=(8,32768));x=x.T.copy() if transpose else x
   u,s,vt=svd(x,full_matrices=False,lapack_driver=driver);n,p=x.shape
   with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
    inp.write(f'{n} {p} {driver}\n'+' '.join(map(str,x.ravel(order='F')))+'\n');inp.seek(0)
    proc=subprocess.Popen([str(bins['reference_svd_driver_backend'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env)
    _,stderr=proc.communicate();peak=peak_memory(proc);assert proc.returncode==0,stderr;out.seek(0);lines=out.read().splitlines()
   assert len(lines)==5 and lines[0]=='CASE 1' and list(map(int,lines[1].split()))==[n,8,p]
   ns=np.fromstring(lines[2],sep=' ');nu=np.fromstring(lines[3],sep=' ').reshape((n,8),order='F');nv=np.fromstring(lines[4],sep=' ').reshape((8,p),order='F')
   np.testing.assert_allclose(ns,s,rtol=3.e-10,atol=3.e-10)
   np.testing.assert_allclose(nu.T@nu,np.eye(8),rtol=3.e-10,atol=3.e-10);np.testing.assert_allclose(nv@nv.T,np.eye(8),rtol=3.e-10,atol=3.e-10)
   error=float(np.max(abs((nu*ns)@nv-x)));assert error<3.e-10
   assert 0<peak<128*1024**2
   raw=[name for name,got,want in [('u',nu,u),('vt',nv,vt)] if not np.allclose(got,want,atol=3.e-10,rtol=3.e-10)]
   wide.append(dict(driver=driver,n=n,p=p,peak_working_set_bytes=peak,reconstruction_max_error=error,raw_differences=raw,avoided_square_bytes=32768**2*8))
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 backend=json.loads((OUT/'backend.json').read_text());gesdd=json.loads((OUT/'gesdd.json').read_text());gesvd=json.loads((OUT/'gesvd.json').read_text())
 r=dict(status='validated_with_recorded_source_factor_differences',native_suites=package['tests'],backend_configurations=backend['configurations'],backend_difference_groups=backend['difference_groups'],gesdd={k:gesdd[k] for k in ['configurations','groups','difference_groups']},gesvd={k:gesvd[k] for k in ['configurations','groups','difference_groups']},guards=len(guards),wide=wide,inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))
if __name__=='__main__':main()
