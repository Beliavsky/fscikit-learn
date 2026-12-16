"""CSC estimator/function integration and owned temporary-build cleanup."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_manifold_csc as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 baseline='a9f3b185';preserved={}
 for name in ['sklearn_kernel_pca.f90','sklearn_manifold.f90','sklearn_tsne.f90','sklearn_spectral.f90','sklearn_cluster.f90']:
  prior=subprocess.run(['git','show',baseline+':src/'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
  current=(ROOT/'src'/name).read_text();body=prior[prior.index('\ncontains\n'):prior.rfind('end module')]
  assert current[current.index('\ncontains\n'):].startswith(body),name
  preserved[name]=__import__('hashlib').sha256(body.encode()).hexdigest()
 prior=subprocess.run(['git','show',baseline+':src/sklearn_csc.f90'],cwd=ROOT,capture_output=True,check=True).stdout
 assert prior.replace(b'\r\n',b'\n')==(ROOT/'src/sklearn_csc.f90').read_bytes().replace(b'\r\n',b'\n')
 scripts=['check_manifold_csc','compare_manifold_csc','compare_kernel_sparse','compare_kernel_state','compare_kernel_real_degree','check_manifold_csc_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py'))for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={};records={}
 for script,exe,name,extra in [('compare_manifold_csc','reference_manifold_csc','direct',[]),('compare_kernel_sparse','reference_kernel_sparse_driver','retained_sparse',[]),('compare_kernel_state','reference_kernel_state_driver','retained_state',[]),('compare_kernel_real_degree','reference_kernel_sparse_driver','retained_degree',[])]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w')as log:run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
  record=json.loads(target.read_bytes());assert not record.get('differences',[]) and not record.get('failures',[])
  records[name]={k:record[k]for k in ['status','configurations','fits','accepted','matching_rejections','groups','input_sha256','native_output_sha256']if k in record}
  if name=='direct':records[name].update(label_permutations=len(record['label_permutations']),coordinate_differing_cases=len(record['raw_coordinate_differences']))
  print(name,records[name],flush=True)
 memory=OUT/'memory.json'
 with (OUT/'memory.log').open('w')as log:run=subprocess.run([sys.executable,str(ROOT/'validation/check_manifold_csc_memory.py'),'--executable',str(bins['test_manifold_csc']),'--report',str(memory)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'memory.log').read_text(errors='replace')
 records['memory']=json.loads(memory.read_bytes());assert records['memory']['verification_complete']
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-manifold-csc-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',preserved_numeric_bodies=dict(baseline=baseline,files=preserved),profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('CSC manifold inputs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
