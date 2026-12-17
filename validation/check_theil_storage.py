"""Audit TheilSen storage adapters, run pinned references, clean owned artifacts."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_theil_storage as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 path='src/sklearn_linear_model.f90'
 old=subprocess.check_output(['git','show','72bc3632:'+path],cwd=ROOT,text=True)
 current=(ROOT/path).read_text()
 start=current.index('    procedure :: fit_matrix=>theil_sen_fit_column')
 end=current.index('  end type',start)
 bindings=current[start:end]
 anchor='    generic :: fit=>fit_stream\n'
 assert old.count(anchor)==1
 expected=old.replace(anchor,anchor+bindings,1)
 start=current.index('  ! sklearn 1.6.1 validate_data(column_or_1d)')
 end=current.index('  ! sklearn 1.6.1 _huber.py',start)
 wrappers=current[start:end]
 assert wrappers.count('  subroutine ')==2 and wrappers.count('  function ')==2
 assert wrappers.count('  real(dp)function ')==6
 anchor='  ! sklearn 1.6.1 _huber.py'
 assert expected.count(anchor)==1
 expected=expected.replace(anchor,wrappers+anchor,1)
 assert expected==current,'unexpected fitting, sampling or other linear-model edit'
 path='src/sklearn_matrix_regression.f90'
 old=subprocess.check_output(['git','show','72bc3632:'+path],cwd=ROOT,text=True)
 expected=old.replace('use sklearn_linear_model,only:linear_regression,ridge,elastic_net\n',
                      'use sklearn_linear_model,only:linear_regression,ridge,elastic_net,theil_sen_regressor\n',1)
 expected=expected.replace('  type is(linear_regression)\n','  type is(linear_regression)\n  type is(theil_sen_regressor)\n',1)
 expected=expected.replace('  type is(linear_regression);call model%fit(x,y,sample_weight)\n',
                          '  type is(linear_regression);call model%fit(x,y,sample_weight)\n  type is(theil_sen_regressor);call model%fit(x,y,sample_weight)\n',1)
 anchor='  type is(svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])'
 assert expected.count(anchor)==2
 expected=expected.replace(anchor,'  type is(theil_sen_regressor);vector=model%predict(x);y=reshape(vector,[size(vector),1])\n'+anchor)
 assert expected==(ROOT/path).read_text(),path
 for path in ['src/sklearn_theil_least_squares.f90','src/sklearn_theil_spatial_median.f90','src/sklearn_sparse.f90','src/sklearn_csc.f90']:
  old=subprocess.check_output(['git','show','72bc3632:'+path],cwd=ROOT)
  assert (ROOT/path).read_bytes().replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n'),path
 return dict(baseline='72bc3632',linear_change='only new TheilSen bindings and ten adapters',matrix_change='only TheilSen capability/fit/predict cases',
             old_fitting_sampling_solver_median_and_dense_prediction_unchanged=True,shared_sparse_routines_unchanged=True)

def check():
 audit_result=audit();package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 scripts=[ROOT/'validation'/n for n in ['build_theil_storage.py','compare_theil_storage.py','check_theil_storage.py',
          'compare_theil_search.py','compare_theil_sen.py','check_theil_storage_memory.py']]
 frozen={str(p):sha(p) for p in scripts}
 def unchanged():
  assert all(sha(p)==h for p,h in package['inputs'].items())
  assert all(sha(p)==h for p,h in frozen.items())
 unchanged()
 subprocess.run([sys.executable,ROOT/'validation/compare_theil_storage.py'],cwd=ROOT,check=True)
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 retained_out=OUT/'retained_search';retained_out.mkdir(exist_ok=True)
 (retained_out/'package_report.json').write_text(json.dumps(package,indent=2)+'\n')
 # Reuse the retained oracle with this consumer's binaries, without editing it.
 import compare_theil_search as search_oracle
 search_oracle.OUT=retained_out
 retained_search=search_oracle.compare()
 subprocess.run([sys.executable,ROOT/'validation/compare_theil_sen.py','--executable',binaries['reference_theil_sen_driver'],
                 '--report',OUT/'retained_direct.json'],cwd=ROOT,check=True,stdout=(OUT/'retained_direct.log').open('w'),stderr=subprocess.STDOUT)
 subprocess.run([sys.executable,ROOT/'validation/check_theil_storage_memory.py','--executable',binaries['test_theil_storage_memory'],
                 '--report',OUT/'memory.json'],cwd=ROOT,check=True)
 unchanged();audit()
 comparison=json.loads((OUT/'storage_comparison.json').read_text())
 direct=json.loads((OUT/'retained_direct.json').read_text());memory=json.loads((OUT/'memory.json').read_text())
 assert comparison['status']=='passed' and retained_search['status']=='passed' and memory['passed']
 assert len(direct['checks'])==123 and all(v['passed'] for v in direct['checks'])
 destination=(OUT/'checked_binaries').resolve()
 assert destination.parent==OUT.resolve() and destination.name=='checked_binaries'
 assert not destination.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for filename,meta in package['binaries'].items():
  p=Path(filename);assert p.resolve().parent==destination
  assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
  count+=1;total+=p.stat().st_size;p.unlink()
 assert not list(destination.iterdir());destination.rmdir()
 loose=[]
 paths=[OUT/'storage.in',OUT/'storage.out',retained_out/'search.in',retained_out/'search.out']
 paths += [OUT/f'retained_theil_{seed}.{suffix}' for seed in [7,42,2026] for suffix in ['in','out']]
 for p in paths:
  if p.exists():
   assert p.resolve().parent in [OUT.resolve(),retained_out.resolve()]
   assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));p.unlink()
 report=dict(status='passed',audit=audit_result,validation_inputs=frozen,tests=package['tests'],workflows=comparison['workflows'],fits=comparison['fits'],
             fields=comparison['fields'],exact_indices=comparison['exact_indices'],exact_rng=comparison['exact_rng'],
             max_abs_error=comparison['max_abs_error'],guards=comparison['guards'],retained_searches=retained_search['searches'],
             retained_cv_fits=retained_search['cv_fits'],retained_refits=retained_search['refits'],retained_direct_checks=len(direct['checks']),memory=memory,
             cleanup=dict(workspace=package['workspace_cleanup'],binaries=dict(files=count,logical_bytes=total),loose=loose))
 report['cleanup']['recorded_logical_bytes']=package['workspace_cleanup']['logical_bytes']+total+sum(p['bytes'] for p in loose)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('TheilSen storage validated; owned checked artifacts removed',flush=True)
 return report

if __name__=='__main__':check()
