"""Projection mutable RNG grids, retained sampling/inverses/compositions and cleanup."""
from pathlib import Path
import argparse,json,os,shutil,stat,subprocess,sys,tempfile
import build_projection_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--reuse-state',action='store_true');args=parser.parse_args()
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-projection-state-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['compare_projection_state','compare_seeded_projections','compare_csr_projections','compare_projection_composition','compare_kernel_feature_composition','check_minibatch_sparse_memory']
 frozen={str(p):sha(p) for p in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
 if args.reuse_state:
  state=json.loads((OUT/'state.json').read_text())
  assert state['status']=='passed' and state['configurations']==3636 and state['fitted_stages']==7272 and state['groups']==79992
  assert state['difference_groups']==0 and state['exact_components_storage_and_rng'] and state['global_numpy_rng_preserved'] and not state['sign_or_basis_substitution']
  assert state['executable_sha256']==sha(bins['reference_projection_state'])
  assert all(sha(path)==h for path,h in state['inputs'].items())
 else:
  run([sys.executable,ROOT/'validation/compare_projection_state.py','--executable',bins['reference_projection_state'],'--report',OUT/'state.json'],'state')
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
 from scipy.sparse import csr_matrix
 guards=[]
 for seed in [-1,-9223372036854775808,4294967296,9223372036854775807]:
  for kind in [0,1]:
   for storage in [0,1]:
    x=np.ones((3,2));model=(GaussianRandomProjection if kind==0 else SparseRandomProjection)(random_state=seed,n_components=1)
    try:model.fit(csr_matrix(x) if storage else x)
    except ValueError as error:source_error=type(error).__name__
    else:raise AssertionError(('Source accepted invalid seed',seed,kind,storage))
    p=subprocess.run([str(bins['projection_state_invalid']),str(seed),str(kind),str(storage)],capture_output=True,text=True,env=env)
    assert p.returncode and 'legacy RNG seed must fit uint32' in p.stdout+p.stderr,(seed,kind,storage,p.stdout,p.stderr)
    guards.append(dict(seed=seed,kind=kind,storage=storage,source_error=source_error,passed=True))
 (OUT/'guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 from check_minibatch_sparse_memory import peak_memory
 p=subprocess.Popen([str(bins['projection_state_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=p.communicate();peak=peak_memory(p)
 assert p.returncode==0 and 'Large mutable sparse projection: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=128,p=200000,k=64,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_design_bytes=128*200000*8,avoided_dense_components_bytes=64*200000*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['projection_state_memory_probe']))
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
