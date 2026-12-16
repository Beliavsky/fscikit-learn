"""Checked bicluster generator streams, integer regression and owned cleanup."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_bicluster_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_bicluster_streams','compare_bicluster_streams','compare_bicluster_datasets']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','2a97a7a0:src/sklearn_bicluster_datasets.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_bicluster_datasets.f90').read_text()
 current=current.replace('shuffle,random_state,random_state_stream)','shuffle,random_state)').replace('    type(legacy_random_state),optional,target,intent(inout)::random_state_stream\n','')
 current=current.replace('    type(legacy_random_state),target::local_rng,local_shuffle_rng\n    type(legacy_random_state),pointer::rng,shuffle_rng','    type(legacy_random_state) :: rng,shuffle_rng')
 current=current.replace('    if(present(random_state_stream))then\n      rng=>random_state_stream\n    else\n      call local_rng%seed(seed);rng=>local_rng\n    end if','    call rng%seed(seed)')
 current=current.replace('      if(present(random_state_stream))then\n        shuffle_rng=>random_state_stream\n      else\n        call local_shuffle_rng%seed(seed);shuffle_rng=>local_shuffle_rng\n      end if\n      ri=permutation(n,shuffle_rng);ci=permutation(p,shuffle_rng)','      call shuffle_rng%seed(seed);ri=permutation(n,shuffle_rng);ci=permutation(p,shuffle_rng)')
 assert current==prior,'all generator arithmetic and validation must remain unchanged'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 results={}
 for script,exe,label in [('compare_bicluster_streams','reference_bicluster_streams','streams'),('compare_bicluster_datasets','reference_bicluster_datasets_driver','retained')]:
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4000:]);results[label]=json.loads((OUT/(label+'.json')).read_bytes());print(label,'PASS',flush=True)
 assert results['streams']['status']=='passed' and all(c['passed'] for c in results['retained']['checks'])
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for suffix in ['.in','.out']:
  p=OUT/('streams'+suffix);assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,whole_module_stream_only_audit_from='2a97a7a0',direct={k:v for k,v in results['streams'].items() if k!='records'},retained={k:v for k,v in results['retained'].items() if k not in ['checks','inventories','configurations']},retained_groups=len(results['retained']['checks']),inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Bicluster streams validated; checked binaries removed',flush=True)
if __name__=='__main__':main()
