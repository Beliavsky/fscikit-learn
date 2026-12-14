"""Projection mutable RNG grids, retained sampling/inverses/compositions and cleanup."""
from pathlib import Path
import argparse,json,os,shutil,stat,subprocess,sys,tempfile
import build_projection_csc as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-projection-csc-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['compare_projection_csc','compare_seeded_projections','compare_csr_projections','compare_projection_composition','compare_kernel_feature_composition','check_minibatch_sparse_memory']
 frozen={str(p):sha(p) for p in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
 run([sys.executable,ROOT/'validation/compare_projection_csc.py','--executable',bins['reference_projection_csc'],'--report',OUT/'state.json'],'state')
 retained={}
 for script,driver,base in [('compare_seeded_projections','reference_seeded_projection_driver','seeded'),('compare_csr_projections','reference_csr_projection_driver','csr')]:
  for sparse in [False,True]:
   label=base+('_sparse_components' if sparse else '_dense_components')
   args=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--profile','checked','--report',OUT/(label+'.json')]
   run(args+(['--sparse-components'] if sparse else []),label)
   report=json.loads((OUT/(label+'.json')).read_text());retained[label]=dict(fixtures=report['fixtures'],checks=len(report['checks']),rejections=len(report['rejections']))
 compositions={}
 for script,driver,label in [('compare_projection_composition','reference_projection_composition_driver','projection_composition'),('compare_kernel_feature_composition','reference_kernel_feature_composition_driver','kernel_composition')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--results-dir',work/label],label)
  report=json.loads((work/label/'report.json').read_text());assert report['status']=='passed' and not report['failures']
  (OUT/(label+'.json')).write_text(json.dumps(report,indent=2)+'\n');compositions[label]=len(report['cases'])
 import numpy as np
 from sklearn.random_projection import GaussianRandomProjection,SparseRandomProjection
 import scipy.sparse as sp
 guards=[]
 for kind in [0,1]:
  for mode in range(9):
   x=np.array([[1.,3.],[2.,4.]])
   model=(GaussianRandomProjection if kind==0 else SparseRandomProjection)(n_components=1,random_state=0)
   source_error=None
   if mode not in [4,5]:
    try:
     if mode!=7:model.fit(sp.csc_matrix(x))
     if mode in [0,1,2]:x[0,0]=np.nan
     elif mode==3:x[0,0]=np.inf
     elif mode==6:x=x[:,:1]
     elif mode==8:x=x[:0]
     if mode in [0,3,8]:model.fit(sp.csc_matrix(x))
     elif mode==2:model.inverse_transform(sp.csc_matrix(x))
     else:model.transform(sp.csc_matrix(x))
    except ValueError as error:source_error=type(error).__name__
    else:raise AssertionError(('Source accepted invalid CSC',kind,mode))
   p=subprocess.run([str(bins['projection_csc_invalid']),str(mode),str(kind)],capture_output=True,text=True,env=env)
   assert p.returncode and 'fscikit-learn:' in p.stdout+p.stderr,(kind,mode,p.stdout,p.stderr)
   assert not any(t in p.stdout+p.stderr for t in ['SIGFPE','Fortran runtime error'])
   guards.append(dict(kind=kind,mode=mode,source_error=source_error,native_storage_contract=mode in [4,5],passed=True))
 (OUT/'guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 from check_minibatch_sparse_memory import peak_memory
 p=subprocess.Popen([str(bins['projection_csc_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=p.communicate();peak=peak_memory(p)
 assert p.returncode==0 and 'Large CSC projection: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=128,p=200000,k=64,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_design_bytes=128*200000*8,avoided_dense_components_bytes=64*200000*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['projection_csc_memory_probe']))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 cases={str(p.relative_to(work)):dict(sha256=sha(p),bytes=p.stat().st_size) for folder in compositions for p in (work/folder).rglob('*') if p.is_file()}
 (OUT/'case_artifacts.json').write_text(json.dumps(cases,indent=2)+'\n')
 state=json.loads((OUT/'state.json').read_text())
 r=dict(status='validated_with_recorded_raw_differences' if state['difference_groups'] else 'passed',native_suites=package['tests'],state={key:state[key] for key in ['configurations','fitted_stages','groups','difference_groups','difference_counts']},retained=retained,compositions=compositions,guards=len(guards),memory=memory,inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))

if __name__=='__main__':main()
