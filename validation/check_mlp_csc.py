"""CSC MLP integration, strict Source traces and safe owned cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile,re
import build_mlp_csc as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 prior=subprocess.run(['git','show','0c1c3a7f:src/sklearn_neural_network.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_neural_network.f90').read_text().replace('  use sklearn_csc,only:csc_matrix,csr_from_csc\n','')
 current='\n'.join(line for line in current.split('\n') if not (line.startswith('    procedure,private::') and '_csc' in line))
 aliases=['fit_csc_vector','fit_csc_indicator','partial_csc_vector','partial_csc_indicator','proba_csc','log_proba_csc','predict_csc','predict_indicator_csc','score_csc_vector','score_csc_indicator','fit_csc_matrix','partial_csc_matrix','predict_multioutput_csc','score_csc_matrix']
 for alias in sorted(aliases,key=len,reverse=True):current=current.replace(','+alias,'')
 a=current.index('  function mlp_csc_rows(');b=current.index('  subroutine check_mlp_csr(',a);current=current[:a]+current[b:]
 assert current==prior,'existing model, optimizer, dense and CSR routine bodies must remain unchanged'
 scripts=['check_mlp_csc','compare_mlp_csc','compare_mlp_sparse','compare_mlp_warm','compare_mlp_partial','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(script,exe,name):
  with (OUT/(name+'.log')).open('w') as log:process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(name+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  print(name,'PASS',flush=True);return json.loads((OUT/(name+'.json')).read_bytes())
 direct=run('compare_mlp_csc','reference_mlp_csc_driver','direct')
 retained=run('compare_mlp_sparse','reference_mlp_sparse_driver','retained')
 guards={}
 for mode in ['nan','tail_nan']:
  process=subprocess.run([str(bins['test_mlp_csc']),mode],cwd=ROOT,env=env,text=True,capture_output=True)
  assert process.returncode==1 and 'MLP CSC input contains NaN or infinity' in process.stdout and 'SIGFPE' not in process.stderr and 'Fortran runtime error' not in process.stderr,(mode,process.stdout,process.stderr)
  guards[mode]=True
 # Independently check sklearn's full-buffer CSC finite validation.
 import numpy as np
 from scipy.sparse import csc_matrix
 from sklearn.neural_network import MLPRegressor
 for mode in guards:
  x=csc_matrix(np.ones((8,4)))
  if mode=='nan':x.data[0]=np.nan
  else:x.data=np.r_[x.data,np.nan];x.indices=np.r_[x.indices,np.array([0],dtype=x.indices.dtype)]
  rejected=False
  try:MLPRegressor(max_iter=1,random_state=0).fit(x,np.ones(8))
  except ValueError:rejected=True
  assert rejected,mode
 process=subprocess.Popen([str(bins['test_mlp_csc']),'memory'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 stdout,stderr=process.communicate();peak=peak_memory(process)
 assert process.returncode==0 and 0<peak<128*1024**2 and 'Large CSC MLP memory case: PASS' in stdout,(stdout,stderr,peak)
 memory=dict(n_samples=4000,n_features=100000,peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_design_bytes=4000*100000*8,stdout=stdout,stderr=stderr)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==meta['sha256'] for p,meta in package['binaries'].items())
 work=Path(package['workspace']).absolute();assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-mlp-csc-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 # Compact the large retained pass inventory, keeping aggregate error evidence.
 checks=retained.pop('checks');retained['groups']=len(checks);retained['failures']=[r for r in checks if not r['passed']]
 retained['max_absolute_errors']={name:max(c['max_abs_error'] for c in checks if c['field']==name) for name in {c['field'] for c in checks}}
 (OUT/'retained.json').write_text(json.dumps(retained,indent=2)+'\n')
 report=dict(status='passed',native_suites=cfg.TESTS,direct={k:direct[k] for k in ['workflows','stages','groups','max_absolute_errors','failures']},retained={k:retained[k] for k in ['workflows','stages','groups','failures']},guards=guards,memory=memory,kernels_unchanged_from='0c1c3a7f',inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('CSC MLP PASS; owned build removed',flush=True)
if __name__=='__main__':main()
