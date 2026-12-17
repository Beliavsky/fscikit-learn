"""Check scoped DGELSD OLS changes against strict installed sklearn oracles."""
from pathlib import Path
import hashlib,json,stat,subprocess,sys
import build_ols_gelsd as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 old=subprocess.check_output(['git','show','5a7eb28e:src/sklearn_ols_core.f90'],cwd=ROOT,text=True)
 expected=old.replace(' use sklearn_common,only:dp,require,check_x,dense_svd',' use sklearn_common,only:dp,require,check_x\n use sklearn_ols_lstsq,only:ols_lstsq',1)
 expected=expected.replace('  real(dp),allocatable::a(:,:),b(:,:),xm(:),ym(:),u(:,:),s(:),v(:,:),coefs(:),projection(:)\n  real(dp)::cutoff','  real(dp),allocatable::a(:,:),b(:,:),xm(:),ym(:),coefs(:)',1)
 expected=expected.replace('  allocate(fit%coefficients(t,p))\n  if(positive)then','  if(positive)then\n   allocate(fit%coefficients(t,p))',1)
 start=expected.index("   fit%solver='svd';allocate(");end=expected.index('  end if\n  fit%intercept',start)
 expected=expected[:start]+"   fit%solver='svd'\n   call ols_lstsq(a,b,fit%coefficients,fit%singular,fit%rank)\n"+expected[end:]
 assert expected==(ROOT/'src/sklearn_ols_core.f90').read_text()
 old=subprocess.check_output(['git','show','5a7eb28e:src/sklearn_linear_model.f90'],cwd=ROOT,text=True)
 expected=old.replace('module sklearn_linear_model\n','module sklearn_linear_model\n  use sklearn_ols_prediction,only:ols_prediction_product\n',1)
 target='    y=matmul(x,transpose(self%coef_matrix_))+spread(self%intercepts_,1,size(x,1))'
 start=expected.index('  function ols_predict_dm(self,x)');end=expected.index('  function ols_predict_sm(self,x)',start)
 part=expected[start:end];assert part.count(target)==1
 part=part.replace(target,'''    if(self%positive)then
      y=matmul(x,transpose(self%coef_matrix_))+spread(self%intercepts_,1,size(x,1))
    else
      y=ols_prediction_product(x,self%coef_matrix_)+spread(self%intercepts_,1,size(x,1))
    endif''',1)
 expected=expected[:start]+part+expected[end:]
 start=expected.index('  function linear_predict(self,x)');end=expected.index('  real(dp) function linear_score',start)
 body=expected[start:end].replace('    integer :: i\n','    integer :: i\n    real(dp),allocatable::ols_values(:,:)\n',1)
 body=body.replace('      y=matmul(x,self%coef_)+self%intercept_', '''      select type(self)
      type is(linear_regression)
        ols_values=ols_prediction_product(x,reshape(self%coef_,[1,size(self%coef_)]));y=ols_values(:,1)+self%intercept_
      class default
        y=matmul(x,self%coef_)+self%intercept_
      end select''',1)
 expected=expected[:start]+body+expected[end:]
 assert expected==(ROOT/'src/sklearn_linear_model.f90').read_text()
 provenance=json.loads((ROOT/'vendor/lapack-svd/GELSD-PROVENANCE.json').read_text())
 assert {Path(v['local']).name for v in provenance['files']}=={'fsk_svd_dgelsd.f90','fsk_svd_dlals0.f90','fsk_svd_dlalsa.f90','fsk_svd_dlalsd.f90'}
 for item in provenance['files']:
  assert hashlib.sha256((ROOT/item['local']).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==item['adapted_sha256_normalized_lf']
 blas=json.loads((ROOT/'vendor/lapack-svd/OLS-BLAS-PROVENANCE.json').read_text())
 assert hashlib.sha256((ROOT/blas['local']).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==blas['local_sha256_normalized_lf']
 assert not subprocess.check_output(['git','diff','--name-only','HEAD','--','vendor/lapack-svd/src'],cwd=ROOT).strip()
 return dict(baseline='5a7eb28e',preprocessing_nnls_sparse_and_ransac_consensus_unchanged=True,new_vendor_routines=4)

def check():
 audited=audit();package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 scripts=[ROOT/'validation'/n for n in ['build_ols_gelsd.py','check_ols_gelsd.py','check_ols_gelsd_memory.py','compare_ols_extended.py',
          'compare_ransac_controls.py','compare_ransac_theil.py','compare_theil_sen.py']]
 frozen={str(p):sha(p) for p in scripts}
 def unchanged():
  assert all(sha(p)==h for p,h in package['inputs'].items())
  assert all(sha(p)==h for p,h in frozen.items())
 unchanged();binaries={Path(p).stem:Path(p) for p in package['binaries']}
 commands=[('ols',['compare_ols_extended.py','--executable',binaries['reference_ols_extended_driver'],'--report',OUT/'ols.json','--unconstrained']),
           ('ransac',['compare_ransac_controls.py','--executable',binaries['reference_ransac_controls_driver'],'--report',OUT/'ransac.json']),
           ('theil',['compare_theil_sen.py','--executable',binaries['reference_theil_sen_driver'],'--report',OUT/'theil.json']),
           ('memory',['check_ols_gelsd_memory.py','--executable',binaries['test_ols_gelsd_memory'],'--report',OUT/'memory.json'])]
 for label,args in commands:
  with (OUT/(label+'.log')).open('w') as log:
   process=subprocess.run([sys.executable,ROOT/'validation'/args[0]]+list(map(str,args[1:])),cwd=ROOT,check=False,stdout=log,stderr=subprocess.STDOUT)
  if process.returncode:
   (OUT/'failure.json').write_text(json.dumps(dict(status='failed',phase=label,returncode=process.returncode,audit=audited),indent=2)+'\n')
   raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-2400:])
  print(label+' PASS',flush=True)
 # Reuse the actual direct-TheilSen RANSAC oracle with this frozen consumer.
 folder=OUT/'theil_ransac';folder.mkdir(exist_ok=True)
 (folder/'package_report.json').write_text(json.dumps(package,indent=2)+'\n')
 import compare_ransac_theil as oracle
 oracle.OUT=folder;theil_ransac=oracle.compare()
 unchanged();audit()
 ols=json.loads((OUT/'ols.json').read_text());ransac=json.loads((OUT/'ransac.json').read_text())
 direct=json.loads((OUT/'theil.json').read_text());memory=json.loads((OUT/'memory.json').read_text())
 assert ols['strict_parity'] and ols['failed_comparison_groups']==0
 assert ransac['configurations']==714 and ransac['failed_configurations']==ransac['native_fit_failures']==0
 assert memory['passed'] and all(v['passed'] for v in direct['checks']) and theil_ransac['status']=='passed'
 destination=(OUT/'checked_binaries').resolve()
 assert destination.parent==OUT.resolve() and destination.name=='checked_binaries'
 assert not destination.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for filename,meta in package['binaries'].items():
  p=Path(filename);assert p.resolve().parent==destination and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  assert sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 assert not list(destination.iterdir());destination.rmdir()
 loose=[]
 paths=[OUT/name for name in ['ransac.in','ransac.stdout','ransac.stderr']]
 paths += [folder/name for name in ['ransac.in','ransac.out','ransac.trace']]
 paths += [OUT/f'retained_theil_{seed}.{suffix}' for seed in [7,42,2026] for suffix in ['in','out']]
 paths += [OUT/'probe'/name for name in ['input.txt','actual.txt']]
 for p in paths:
  if p.exists():
   assert p.resolve().parent in [OUT.resolve(),folder.resolve(),(OUT/'probe').resolve()]
   assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)));p.unlink()
 report=dict(status='passed',audit=audited,validation_inputs=frozen,tests=package['tests'],
             ols={k:ols[k] for k in ['configurations','successful_fits','source_rejections','groups','max_scaled_error','strict_parity']},
             ransac={k:ransac[k] for k in ['configurations','successful_fits','source_rejections','failed_configurations','native_fit_failures','input_sha256']},
             theil_direct_checks=len(direct['checks']),theil_ransac={k:theil_ransac[k] for k in ['configurations','accepted','rejected','max_abs_error']},
             memory=memory,cleanup=dict(workspace=package['workspace_cleanup'],binaries=dict(files=count,logical_bytes=total),loose=loose))
 report['cleanup']['recorded_logical_bytes']=package['workspace_cleanup']['logical_bytes']+total+sum(p['bytes'] for p in loose)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('OLS GELSD references passed; generated artifacts removed',flush=True)
 return report

if __name__=='__main__':check()
