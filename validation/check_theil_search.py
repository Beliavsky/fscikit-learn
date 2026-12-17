"""Audit scoped adapters, compare actual sklearn, and remove owned build artifacts."""
from pathlib import Path
import hashlib, json, os, stat, subprocess, sys
import build_theil_search as cfg
ROOT=cfg.ROOT; OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 changes={
  'src/sklearn_imputer_estimators.f90':[
   ('module sklearn_imputer_estimators\n','module sklearn_imputer_estimators\n use sklearn_theil_search,only:reset_theil_fit\n'),
   ('  class(*),allocatable,intent(out)::model\n','  class(*),allocatable,intent(out)::model\n  logical::handled\n'),
   ('  allocate(model,source=prototype)\n','  allocate(model,source=prototype)\n  call reset_theil_fit(model,handled);if(handled)return\n')],
  'src/sklearn_search_adapters.f90':[
   ('module sklearn_search_adapters\n','module sklearn_search_adapters\n  use sklearn_theil_search,only:reset_theil_fit,set_theil_parameter\n'),
   ('    call reset_dummy_fit(model,handled);if(handled)return\n','    call reset_dummy_fit(model,handled);if(handled)return\n    call reset_theil_fit(model,handled);if(handled)return\n'),
   ('    call set_dummy_parameter(model,name,value,done);if(done)return\n','    call set_dummy_parameter(model,name,value,done);if(done)return\n    call set_theil_parameter(model,name,value,done);if(done)return\n')],
  'src/sklearn_feature_composition.f90':[
   ('module sklearn_feature_composition\n','module sklearn_feature_composition\n  use sklearn_theil_search,only:reset_theil_fit\n'),
   ('    call reset_dummy_fit(model,handled);if(handled)return\n','    call reset_dummy_fit(model,handled);if(handled)return\n    call reset_theil_fit(model,handled);if(handled)return\n')],
  'src/sklearn_matrix_regression.f90':[
   ('module sklearn_matrix_regression\n','module sklearn_matrix_regression\n use sklearn_theil_search,only:reset_theil_fit\n'),
   ('  type(multi_task_lasso_cv)::lasso_cv\n','  type(multi_task_lasso_cv)::lasso_cv\n  logical::handled\n  call reset_theil_fit(model,handled);if(handled)return\n')]}
 for path,replacements in changes.items():
  expected=subprocess.check_output(['git','show','5bf3bc50:'+path],cwd=ROOT,text=True)
  for old,new in replacements:
   assert expected.count(old)==1,(path,old)
   expected=expected.replace(old,new,1)
  assert (ROOT/path).read_text()==expected,path
 # Fitting, sampling, solving and prediction kernels are unchanged.
 for path in ['src/sklearn_linear_model.f90','src/sklearn_theil_least_squares.f90','src/sklearn_theil_spatial_median.f90']:
  expected=subprocess.check_output(['git','show','5bf3bc50:'+path],cwd=ROOT)
  assert (ROOT/path).read_bytes().replace(b'\r\n',b'\n')==expected.replace(b'\r\n',b'\n'),path
 return dict(baseline='5bf3bc50',integration_files=list(changes),numerical_kernels_unchanged=True)

def check():
 OUT.mkdir(parents=True,exist_ok=True)
 audit_result=audit()
 scripts=[ROOT/'validation'/name for name in ['build_theil_search.py','compare_theil_search.py','compare_theil_sen.py','check_theil_search.py']]
 frozen={str(p):sha(p) for p in scripts}
 package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed'
 def unchanged():
  assert all(sha(p)==h for p,h in package['inputs'].items())
  assert all(sha(p)==h for p,h in frozen.items())
 unchanged()
 subprocess.run([sys.executable,ROOT/'validation/compare_theil_search.py'],cwd=ROOT,check=True)
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 subprocess.run([sys.executable,ROOT/'validation/compare_theil_sen.py','--executable',binaries['reference_theil_sen_driver'],
                 '--report',OUT/'retained.json'],cwd=ROOT,check=True)
 unchanged();audit()
 comparison=json.loads((OUT/'comparison.json').read_text())
 retained=json.loads((OUT/'retained.json').read_text())
 assert comparison['status']=='passed'
 # Cleanup is restricted to this build's hash-verified staged binaries.
 destination=(OUT/'checked_binaries').resolve()
 assert destination.parent==OUT.resolve() and destination.name=='checked_binaries'
 assert not destination.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for filename,meta in package['binaries'].items():
  p=Path(filename)
  assert p.resolve().parent==destination and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  assert sha(p)==meta['sha256']
  count+=1;total+=p.stat().st_size;p.unlink()
 assert not list(destination.iterdir());destination.rmdir()
 loose=[]
 for name in ['search.in','search.out']+[f'retained_theil_{seed}.{suffix}' for seed in [7,42,2026] for suffix in ['in','out']]:
  p=OUT/name
  if p.exists():
   assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size));p.unlink()
 report=dict(status='passed',audit=audit_result,validation_inputs=frozen,tests=package['tests'],
             searches=comparison['searches'],cv_fits=comparison['cv_fits'],refits=comparison['refits'],
             fields=comparison['fields'],guards=comparison['guards'],max_abs_error=comparison['max_abs_error'],
             retained=retained,cleanup=dict(workspace=package['workspace_cleanup'],binaries=dict(files=count,logical_bytes=total),loose=loose))
 report['cleanup']['recorded_logical_bytes']=package['workspace_cleanup']['logical_bytes']+total+sum(p['bytes'] for p in loose)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('TheilSen search validated; owned checked artifacts removed',flush=True)
 return report

if __name__=='__main__':check()
