"""Checked bandwidth streams, integer regression and owned cleanup."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_bandwidth_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_bandwidth_streams','compare_bandwidth_streams','compare_bandwidth_batches','check_bandwidth_memory']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','96d668ea:src/sklearn_cluster.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_cluster.f90').read_text()
 current=current.replace('estimate_bandwidth(x,quantile,n_samples,random_state,random_state_stream)','estimate_bandwidth(x,quantile,n_samples,random_state)')
 current=current.replace('    type(legacy_random_state),optional,target,intent(inout)::random_state_stream\n    type(legacy_random_state),target::local_rng\n    type(legacy_random_state),pointer::rng','    type(legacy_random_state) :: rng')
 current=current.replace('    if(present(random_state_stream))then\n      rng=>random_state_stream\n    else\n      call local_rng%seed(seed);rng=>local_rng\n    end if','    call rng%seed(seed)')
 assert current==prior,'all production code apart from bandwidth stream integration must be unchanged'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 results={}
 for script,exe,label in [('compare_bandwidth_streams','reference_bandwidth_streams','streams'),('compare_bandwidth_batches','reference_bandwidth_batches_driver','retained'),('check_bandwidth_memory','reference_bandwidth_batches_driver','memory')]:
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4000:]);results[label]=json.loads((OUT/(label+'.json')).read_bytes());print(label,'PASS',flush=True)
 assert results['streams']['status']=='passed' and not results['retained']['failures'] and results['memory']['passed']
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for label in ['streams','retained']:
  for suffix in ['.in','.out']:
   p=OUT/(label+suffix);assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,whole_module_stream_only_audit_from='96d668ea',direct={k:v for k,v in results['streams'].items() if k!='records'},retained={k:v for k,v in results['retained'].items() if k!='records'},memory=results['memory'],inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Bandwidth streams validated; checked binaries removed',flush=True)
if __name__=='__main__':main()
