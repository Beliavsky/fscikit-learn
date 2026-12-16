"""IsolationForest stream routes, retained oracles and safe artifact cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_isolation_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 scripts=['check_isolation_streams','compare_isolation_streams','compare_isolation_forest','compare_isolation_csr','compare_isolation_missing','sklearn_tree_runtime','check_isolation_csr_memory']
 for name in scripts:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','3974888a:src/sklearn_isolation_forest.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_isolation_forest.f90').read_text();reviewed={}
 for pattern in [r'^  subroutine fit\(.*?^  end subroutine',r'^  function fit_predict\(.*?^  end function']:
  old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0];reviewed[pattern]=sha_text=hashlib.sha256(new.encode()).hexdigest();current=current.replace(new,old)
 assert current==prior,'all non-fitting production code must be unchanged'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 results={}
 for script,exe,label in [('compare_isolation_streams','reference_isolation_streams','streams'),('compare_isolation_forest','reference_isolation_driver','retained'),('compare_isolation_csr','reference_isolation_csr_driver','csr'),('check_isolation_csr_memory','test_isolation_csr','memory')]:
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4000:]);results[label]=json.loads((OUT/(label+'.json')).read_bytes());print(label,'PASS',flush=True)
 assert results['streams']['status']=='passed' and all(c['passed'] for c in results['retained']['checks']) and results['csr']['verification_complete'] and results['memory']['passed']
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for label in ['retained_io','csr_io']:
  folder=OUT/label
  if folder.exists():
   assert folder.resolve().parent==OUT.resolve() and not folder.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   for p in folder.iterdir():
    assert p.is_file() and p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
   folder.rmdir()
 for suffix in ['.in','.out']:
  p=OUT/('streams'+suffix);assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,whole_module_fitting_only_audit_from='3974888a',reviewed_fitting_sha256=reviewed,direct={k:v for k,v in results['streams'].items() if k!='records'},retained_groups=len(results['retained']['checks']),csr={k:v for k,v in results['csr'].items() if k not in ['records','forests']},memory=results['memory'],inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('IsolationForest streams validated; checked binaries removed',flush=True)
if __name__=='__main__':main()
