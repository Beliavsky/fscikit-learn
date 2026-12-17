"""ARD EV-driver validation, explicitly retaining four strict integration failures."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_ard_matvec as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
EXISTING=[54,59,66,71]
BASELINE=[54,59,66,71,102,107,114,119]

def main():
 before=subprocess.check_output(['git','show','875781e9:src/sklearn_ard_core.f90'],cwd=ROOT).decode()
 changes=[
  ('use sklearn_ridge_estimator_core,only:column_means','use sklearn_ridge_estimator_core,only:column_means\n  use sklearn_numpy_matvec,only:numpy_matvec\n  use sklearn_ols_prediction,only:ols_prediction_product'),
  ('rss=numpy_sum((yc-matmul(xc,coef))**2)','rss=numpy_sum((yc-numpy_matvec(xc,coef,c_order=.true.))**2)'),
  ('a=alpha*matmul(transpose(xc(:,keep)),xc(:,keep))','a=alpha*ols_prediction_product(transpose(xc(:,keep)),transpose(xc(:,keep)))'),
  ('a=matmul(z,transpose(xc(:,keep)))','a=ols_prediction_product(z,xc(:,keep))'),
  ('sigma=-matmul(transpose(z),matmul(hermitian_inverse(a),z))','sigma=-ols_prediction_product(transpose(z),transpose(ols_prediction_product(hermitian_inverse(a),transpose(z))))'),
  ('coef(keep)=alpha*matmul(sigma,matmul(transpose(xc(:,keep)),yc))','coef(keep)=alpha*numpy_matvec(sigma,numpy_matvec(xc(:,keep),yc,transposed=.true.),c_order=.true.)')]
 expected=before
 for old,new in changes:assert expected.count(old)==1;expected=expected.replace(old,new)
 assert expected==(ROOT/'src/sklearn_ard_core.f90').read_text()
 before=subprocess.check_output(['git','show','875781e9:src/sklearn_ard_pinvh.f90'],cwd=ROOT).decode()
 expected=before.replace('use sklearn_common,only:dp,require','use sklearn_common,only:dp,require\n use sklearn_ols_prediction,only:ols_prediction_product').replace('fsk_svd_dsyev','fsk_svd_ard_dsyev').replace('b=matmul(retained*spread(reciprocal,1,n),transpose(retained))','b=ols_prediction_product(retained*spread(reciprocal,1,n),retained)')
 assert expected==(ROOT/'src/sklearn_ard_pinvh.f90').read_text()
 provenance=json.loads((ROOT/'vendor/lapack-svd/ARD-EV-PROVENANCE.json').read_text())
 upstream={}
 for name in ['PROVENANCE.json','EIGH-PROVENANCE.json','PINVH-PROVENANCE.json']:
  for f in json.loads((ROOT/'vendor/lapack-svd'/name).read_text())['files']:
   upstream[f['local']]=f['adapted_sha256_normalized_lf']
 for f in provenance['files']:
  assert f['source_sha256_normalized_lf']==upstream[f['source']]
  for path,key in [(f['source'],'source_sha256_normalized_lf'),(f['local'],'local_sha256_normalized_lf')]:
   assert hashlib.sha256((ROOT/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==f[key]
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 probe=json.loads((OUT/'probe/report.json').read_text());assert probe['status']=='passed_with_existing_ard_failures'
 assert probe['old_grid']['failures']==BASELINE and probe['current_grid']['failures']==EXISTING
 assert all(sha(p)==h for p,h in package['inputs'].items())
 assert all(sha(p)==m['sha256'] for p,m in package['binaries'].items())
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_ard_matvec.py','compare_ard.py','compare_ard_pinvh.py','check_ard.py','compare_bayesian_ridge.py','import_ard_ev.py','probe_ard_matvec.py']
 validators={str(ROOT/'validation'/p):sha(ROOT/'validation'/p) for p in scripts}
 report=dict(status='running',strict_ard_parity=False,existing_strict_failures=EXISTING,resolved_failures=[102,107,114,119],baseline_strict_failures=BASELINE,validators=validators,package=package,checks=[])
 def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 def run(script,args,label,expected_returncode=0):
  save();print('Checking '+label,flush=True)
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,ROOT/'validation'/script,*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  report['checks'].append(dict(name=label,returncode=p.returncode,expected_returncode=expected_returncode));save()
  assert p.returncode==expected_returncode,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4000:])
 run('compare_ard.py',['--executable',binaries['reference_ard_driver'],'--report',OUT/'controls.json'],'controls',1)
 controls=json.loads((OUT/'controls.json').read_text());assert controls['failures']==EXISTING and controls['configurations']==152
 baseline=json.loads((OUT/'probe/old_grid.json').read_text())
 assert [r['input'] for r in controls['records']]==[r['input'] for r in baseline['records']]
 report['input_payload_sha256']=hashlib.sha256(''.join(r['input'] for r in controls['records']).encode()).hexdigest()
 report['passing_ard_configurations']=controls['configurations']-len(controls['failures'])
 run('compare_ard_pinvh.py',['--executable',binaries['reference_ard_pinvh'],'--report',OUT/'pinvh.json'],'pinvh')
 run('compare_ard_pinvh.py',['--executable',binaries['reference_ard_pinvh'],'--report',OUT/'pinvh_blocked.json','--blocked'],'pinvh_blocked')
 run('compare_ard_pinvh.py',['--executable',binaries['reference_ard_pinvh'],'--report',OUT/'pinvh_scaled.json','--scaled'],'pinvh_scaled')
 run('check_ard.py',['--executable',binaries['reference_ard_invalid_driver'],'--report',OUT/'guards.json'],'guards')
 run('compare_bayesian_ridge.py',['--executable',binaries['reference_bayesian_ridge_driver'],'--report',OUT/'retained_bayesian.json'],'retained_bayesian')
 assert all(sha(p)==h for p,h in validators.items())
 assert all(sha(p)==h for p,h in package['inputs'].items())
 assert all(sha(p)==m['sha256'] for p,m in package['binaries'].items())
 folder=OUT/'checked_binaries';assert folder.resolve().parent==OUT.resolve()
 assert not folder.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  assert sha(p)==meta['sha256'];total+=p.stat().st_size;count+=1;p.unlink()
 folder.rmdir()
 generated=[]
 for base,stems in [(OUT,['controls','pinvh','pinvh_blocked','pinvh_scaled','retained_bayesian']),(OUT/'probe',['old_grid','current_grid','old_factor_grid','current_factor_grid'])]:
  for stem in stems:
   for suffix in ['.in','.out']:generated.append(base/(stem+suffix))
 for p in generated:
  if p.exists():
   assert p.resolve().is_relative_to(OUT.resolve()) and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   total+=p.stat().st_size;count+=1;p.unlink()
 report.update(status='passed_with_existing_ard_failures',artifact_cleanup=dict(files=count,logical_bytes=total,checked_binaries_removed=not folder.exists()))
 report['total_cleanup_bytes']=total+package['workspace_cleanup']['logical_bytes']+probe['cleanup']['logical_bytes']
 save();print('ARD EV-driver validation complete; four strict ARD integration failures remain',flush=True)

if __name__=='__main__':main()
