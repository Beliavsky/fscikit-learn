"""Public Bagging streams, retained integer oracle and owned cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_bagging_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_bagging_streams','compare_bagging_streams','compare_bagging_prior','compare_bagging','compare_weighted_trees','sklearn_tree_runtime']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','44b96235:src/sklearn_bagging.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_bagging.f90').read_text();reviewed={}
 names=['classifier_fit','classifier_fit_csr','classifier_fit_csc','regressor_fit','regressor_fit_csr','regressor_fit_csc','regressor_matrix_fit','regressor_matrix_fit_csr','regressor_matrix_fit_csc','controls','fit_members']
 for name in names:
  pattern=r'^  subroutine '+name+r'\(.*?^  end subroutine';old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0]
  reviewed[name]=hashlib.sha256(new.encode()).hexdigest();current=current.replace(new,old)
 assert current==prior,'all non-fitting Bagging code must remain unchanged'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 with (OUT/'streams.log').open('w') as log:
  p=subprocess.run([sys.executable,str(ROOT/'validation/compare_bagging_streams.py'),'--executable',str(bins['reference_bagging_streams']),'--report',str(OUT/'streams.json')],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 assert p.returncode==0,(OUT/'streams.log').read_text(errors='replace')[-4000:];direct=json.loads((OUT/'streams.json').read_bytes());assert direct['status']=='passed';print('streams PASS',flush=True)
 retained_dir=OUT/'retained';retained_dir.mkdir(exist_ok=True)
 with (OUT/'retained.log').open('w') as log:
  p=subprocess.run([sys.executable,str(ROOT/'validation/compare_bagging_prior.py'),'--executable',str(bins['reference_bagging_driver']),'--prior',str(bins['reference_bagging_prior']),'--results-dir',str(retained_dir)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 assert p.returncode==0,(OUT/'retained.log').read_text(errors='replace')[-4000:];retained=json.loads((retained_dir/'bagging_checked.json').read_bytes());assert all(c['passed'] for c in retained['checks']);prior=json.loads((retained_dir/'prior_report.json').read_bytes());assert prior['status']=='passed';print('retained PASS for all fixtures and three matched LogisticRegression solvers',flush=True)
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for suffix in ['.in','.out']:
  p=OUT/('streams'+suffix);assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 for folder in [retained_dir,retained_dir/'lbfgs',retained_dir/'newton-cholesky']:
  assert folder.resolve()==retained_dir.resolve() or folder.resolve().parent==retained_dir.resolve()
  assert not folder.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  for name in ['bagging_input.txt','bagging_output.txt','bagging_prior_output.txt']:
   p=folder/name
   if p.exists():
    assert p.is_file() and p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,baseline=package['baseline'],integer_regression={k:v for k,v in prior.items() if k!='records'},non_fitting_module_audit_from='44b96235',reviewed_fit_sha256=reviewed,direct={k:v for k,v in direct.items() if k!='records'},retained={k:v for k,v in retained.items() if k not in ['checks']},retained_groups=len(retained['checks']),inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Bagging streams validated; checked executables removed',flush=True)
if __name__=='__main__':main()
