"""Checked covariance query regression and verified owned artifact cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_covariance_queries as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_covariance_queries','compare_covariance_queries','compare_covariance_precision','compare_covariance_query_dispatch','compare_pairwise_dispatch','compare_kernel_sparse']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','a4440bde:src/sklearn_covariance.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_covariance.f90').read_text().replace('  use sklearn_pairwise_distances,only:scipy_mahalanobis\n','')
 original=re.search(r'^  function cov_mahalanobis\(.*?^  end function',prior,re.M|re.S)[0]
 changed=re.search(r'^  function cov_mahalanobis\(.*?^  end function',current,re.M|re.S)[0]
 assert current.replace(changed,original)==prior,'all non-query production code must be unchanged'
 pair_prior=subprocess.run(['git','show','a4440bde:src/sklearn_pairwise_distances.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 pair_current=(ROOT/'src/sklearn_pairwise_distances.f90').read_text()
 pattern=r'^ real\(dp\)function scipy_mahalanobis\(.*?^ end function'
 old_helper=re.search(pattern,pair_prior,re.M|re.S)[0];new_helper=re.search(pattern,pair_current,re.M|re.S)[0]
 assert pair_current.replace(new_helper,old_helper)==pair_prior,'only the reviewed Mahalanobis helper may change'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 guards=[]
 for action in ['get_unfitted','score_unfitted','distance_unfitted','score_width','distance_width','score_empty','distance_empty']:
  p=subprocess.run([str(bins['test_covariance_precision']),action],capture_output=True,text=True,env=env)
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'unexpectedly accepted' not in p.stdout,(action,p.stdout,p.stderr)
  guards.append(dict(action=action,returncode=p.returncode,stdout=p.stdout))
 results={}
 for script,exe,option,label in [('compare_covariance_queries','reference_covariance_queries','--executable','queries'),('compare_covariance_precision','reference_covariance_precision_driver','--exe','retained'),('compare_covariance_query_dispatch','reference_pairwise_dispatch_driver','--executable','dispatch')]:
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),option,str(bins[exe]),'--report',str(OUT/(label+'.json'))],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4000:]);results[label]=json.loads((OUT/(label+'.json')).read_bytes());print(label,'PASS',flush=True)
 assert results['queries']['status']=='passed' and results['retained']['verification_complete'] and not results['dispatch']['failures']
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,guards=guards,whole_module_query_only_audit_from='a4440bde',query_body_sha256=hashlib.sha256(changed.encode()).hexdigest(),pairwise_helper_sha256=hashlib.sha256(new_helper.encode()).hexdigest(),results=results,inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total)),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Covariance queries validated; checked binaries removed',flush=True)
if __name__=='__main__':main()
