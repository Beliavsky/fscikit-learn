"""Audit direct TheilSen RANSAC routing, compare Source and clean owned builds."""
from pathlib import Path
import hashlib,json,stat,subprocess,sys
import build_ransac_theil as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 old=subprocess.check_output(['git','show','853f028b:src/sklearn_linear_model.f90'],cwd=ROOT,text=True)
 expected=old
 replacements=[
 ('    type(huber_regressor)::huber\n','    type(huber_regressor)::huber\n    type(theil_sen_regressor)::theil\n'),
 ('      allocate(model,source=huber)\n','''      allocate(model,source=huber)
    type is(theil_sen_regressor)
      theil%fit_intercept=prototype%fit_intercept;theil%n_subsamples=prototype%n_subsamples
      theil%max_subpopulation=prototype%max_subpopulation;theil%max_iter=prototype%max_iter
      theil%tol=prototype%tol;theil%random_state=prototype%random_state
      allocate(model,source=theil)
'''),
 ('''    type is(ard_regression)
      call require(allocated(x%dense),'ARDRegression RANSAC base requires dense features')
      call require(.not.present(weights),'ARDRegression RANSAC base does not accept sample weights')
      call model%fit(x%dense,y,weights)
''','''    type is(ard_regression)
      call require(allocated(x%dense),'ARDRegression RANSAC base requires dense features')
      call require(.not.present(weights),'ARDRegression RANSAC base does not accept sample weights')
      call model%fit(x%dense,y,weights)
    type is(theil_sen_regressor)
      call require(allocated(x%dense),'TheilSen RANSAC base requires dense features')
      call require(size(y,2)==1,'TheilSen RANSAC base requires one target column')
      call require(.not.present(weights),'TheilSen RANSAC base does not accept sample weights')
      ! Source replaces the base seed with RANSAC's shared RandomState object.
      if(present(rng_state))then
        call model%fit(x%dense,y,random_state=rng_state)
      else
        call model%fit(x%dense,y)
      endif
'''),
 ('    type is(huber_regressor);values=ransac_scalar_prediction(model,x)\n','    type is(huber_regressor);values=ransac_scalar_prediction(model,x)\n    type is(theil_sen_regressor);values=ransac_scalar_prediction(model,x)\n'),
 ('    type is(huber_regressor);value=ransac_scalar_r2(model,x,y,weights)\n','    type is(huber_regressor);value=ransac_scalar_r2(model,x,y,weights)\n    type is(theil_sen_regressor);value=ransac_scalar_r2(model,x,y,weights)\n'),
 ('''      type is(ard_regression)
        call require(.not.present(sample_weight),'ARDRegression RANSAC base does not accept sample weights')
''','''      type is(ard_regression)
        call require(.not.present(sample_weight),'ARDRegression RANSAC base does not accept sample weights')
      type is(theil_sen_regressor)
        call require(.not.present(sample_weight),'TheilSen RANSAC base does not accept sample weights')
''')]
 for before,after in replacements:
  assert expected.count(before)==1,before;expected=expected.replace(before,after,1)
 assert expected==(ROOT/'src/sklearn_linear_model.f90').read_text(),'unexpected production change'
 return dict(baseline='853f028b',production_change='only 20 added lines for direct TheilSen clone/train/predict/score/weight rejection',
             consensus_loop_and_all_numerical_kernels_unchanged=True)

def check():
 audited=audit();package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 scripts=[ROOT/'validation'/n for n in ['build_ransac_theil.py','compare_ransac_theil.py','check_ransac_theil.py',
          'compare_ransac_controls.py','compare_theil_sen.py','compare_theil_stream.py','verify_csc_ransac.py']]
 frozen={str(p):sha(p) for p in scripts}
 def unchanged():
  assert all(sha(p)==h for p,h in package['inputs'].items())
  assert all(sha(p)==h for p,h in frozen.items())
 unchanged();subprocess.run([sys.executable,ROOT/'validation/compare_ransac_theil.py'],cwd=ROOT,check=True)
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 commands=[('ols', ['compare_ransac_controls.py','--executable',binaries['reference_ransac_controls_driver'],'--report',OUT/'retained_ols.json']),
           ('theil', ['compare_theil_sen.py','--executable',binaries['reference_theil_sen_driver'],'--report',OUT/'retained_theil.json']),
           ('stream',['compare_theil_stream.py','--executable',binaries['reference_theil_stream'],'--report',OUT/'retained_stream.json'])]
 for label,args in commands:
  args=[ROOT/'validation'/args[0]]+args[1:]
  with (OUT/('retained_'+label+'.log')).open('w') as log:
   process=subprocess.run([sys.executable]+list(map(str,args)),cwd=ROOT,check=False,stdout=log,stderr=subprocess.STDOUT)
  if label=='ols':
   prior=json.loads((OUT/'retained_ols.json').read_text())
   failed=[i for i,c in enumerate(prior['records']) if c['differences']]
   expected=[3,9,15,39,45,51,81,87,219,225,231,255,261,267,291,297,303]
   assert process.returncode==1 and failed==expected,(process.returncode,failed)
   assert prior['configurations']==714 and prior['successful_fits']==599 and prior['source_rejections']==115
   assert prior['native_fit_failures']==1
   assert prior['input_sha256']=='934b613d2a07c4beff68cdf2c5153dd8f27ddd6119ccbca5801f3fed9cfc0fea'
   assert all(prior['records'][i]['case']['threshold']==0 and prior['records'][i]['case']['min_real']==1 for i in failed)
   qualification=dict(strict_passed=False,returncode=process.returncode,failed_indices=failed,source='validation/verify_csc_ransac.py and docs/COVERAGE.md: prior 714-case OLS RANSAC strict failures',input_sha256=prior['input_sha256'])
   (OUT/'retained_ols_qualification.json').write_text(json.dumps(qualification,indent=2)+'\n')
   print('retained OLS: same 17 documented STRICT FAILURES; standalone exit remains 1',flush=True)
  else:
   assert process.returncode==0,(label,process.returncode)
   print('retained '+label+' PASS',flush=True)
 unchanged();audit()
 comparison=json.loads((OUT/'comparison.json').read_text());ols=json.loads((OUT/'retained_ols.json').read_text())
 theil=json.loads((OUT/'retained_theil.json').read_text());stream=json.loads((OUT/'retained_stream.json').read_text())
 assert comparison['status']==stream['status']=='passed' and ols['failed_configurations']==17
 assert len(theil['checks'])==123 and all(v['passed'] for v in theil['checks'])
 destination=(OUT/'checked_binaries').resolve()
 assert destination.parent==OUT.resolve() and destination.name=='checked_binaries'
 assert not destination.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==destination and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  assert sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 assert not list(destination.iterdir());destination.rmdir()
 loose=[]
 names=['ransac.in','ransac.out','ransac.trace','retained_ols.in','retained_ols.stdout','retained_ols.stderr','retained_stream.in','retained_stream.out']
 names += [f'retained_theil_{seed}.{suffix}' for seed in [7,42,2026] for suffix in ['in','out']]
 for name in names:
  p=OUT/name
  if p.exists():
   assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));p.unlink()
 report=dict(status='addition_passed_with_known_ols_failures',source_strict_parity=False,audit=audited,validation_inputs=frozen,tests=package['tests'],
             configurations=comparison['configurations'],accepted=comparison['accepted'],rejected=comparison['rejected'],
             fields=comparison['fields'],outer_indices=comparison['outer_indices'],inner_indices=comparison['inner_indices'],
             trace_models=comparison['trace_models'],successful_outer_fits=comparison['successful_outer_fits'],guards=comparison['guards'],max_abs_error=comparison['max_abs_error'],
             retained_ols=dict(configurations=ols['configurations'],successful_fits=ols['successful_fits'],source_rejections=ols['source_rejections'],strict_failures=ols['failed_configurations'],qualification=qualification),
             retained_theil_checks=len(theil['checks']),retained_stream={k:stream[k] for k in ['configurations','fits','fields','exact_subset_indices','exact_rng_observations','max_abs_error']},
             cleanup=dict(workspace=package['workspace_cleanup'],binaries=dict(files=count,logical_bytes=total),loose=loose))
 report['cleanup']['recorded_logical_bytes']=package['workspace_cleanup']['logical_bytes']+total+sum(p['bytes'] for p in loose)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('RANSAC/TheilSen validated; owned checked artifacts removed',flush=True)
 return report

if __name__=='__main__':check()
