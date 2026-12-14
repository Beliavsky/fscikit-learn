"""Independently audit Fourier RNG evidence, retained checks and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/kernel_csc'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==12 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 bins={Path(path).stem:v['sha256'] for path,v in p['binaries'].items()}
 rng=json.loads((OUT/'rng.json').read_text())
 assert rng['configurations']==966 and rng['fitted_stages']==3864 and rng['groups']==33984 and rng['adapter_group_pairs']==16992
 assert rng['exact_rng'] and rng['global_numpy_rng_preserved'] and not rng['sign_or_basis_substitution']
 assert rng['exact_native_csr_adapter'] and rng['exact_source_csr_conversion']
 assert rng['difference_groups']==len(rng['differences'])==sum(rng['difference_counts'].values())
 assert all(d['case']['kind']==1 and d['field'] in ['normalization','train','query'] for d in rng['differences'])
 assert {(d['index'],d['stage'],d['field']) for d in rng['differences'] if d['route']==0}=={(d['index'],d['stage'],d['field']) for d in rng['differences'] if d['route']==1}
 assert all(sha(path)==h for path,h in rng['inputs'].items()) and rng['executable_sha256']==bins['reference_kernel_csc']
 assert r['status']==('validated_with_recorded_raw_differences' if rng['difference_groups'] else 'passed')
 rbf=json.loads((OUT/'rbf.json').read_text());assert rbf['fixtures']==1064 and len(rbf['checks'])==8512 and len(rbf['rejections'])==33 and rbf['source_nonfinite_values']==522 and all(c['passed'] for c in rbf['checks']) and all(c['passed'] for c in rbf['rejections'])
 for path,h in rbf['hashes'].items():
  if path in p['binaries']:assert h==p['binaries'][path]['sha256']
  else:assert sha(path)==h
 chi2=json.loads((OUT/'chi2.json').read_text());assert len(chi2['checks'])==204 and all(c['passed'] for c in chi2['checks'])
 composition=json.loads((OUT/'composition.json').read_text());assert composition['status']=='passed' and not composition['failures'] and len(composition['cases'])==236
 assert all(sha(path)==h for path,h in composition['source_hashes'].items())
 for label,fixtures,checks,rejections in [('nystroem_dense',408,5760,30),('nystroem_csr',870,15018,29)]:
  retained=json.loads((OUT/(label+'.json')).read_text())
  assert retained['fixtures']==fixtures and len(retained['checks'])==checks and len(retained['rejections'])==rejections
  assert all(c['passed'] for c in retained['checks']) and all(c['passed'] for c in retained['rejections'])
  assert r['retained_nystroem'][label]==dict(fixtures=fixtures,checks=checks,rejections=rejections)
  for path,h in retained['hashes'].items():
   if path in p['binaries']:assert h==p['binaries'][path]['sha256']
   else:assert sha(path)==h
 degree=json.loads((OUT/'degree.json').read_text());assert degree['configurations']==1020 and degree['accepted']==900 and degree['rejected']==120 and degree['groups']==3600 and degree['difference_groups']==0
 for path,h in degree['inputs'].items():
  if path in p['binaries']:assert h==p['binaries'][path]['sha256']
  else:assert sha(path)==h
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards)==20 and all(g['passed'] for g in guards)
 assert sum(g['native_storage_contract'] for g in guards)==6 and all(g['source_error'] in ['ValueError','TypeError'] for g in guards if not g['native_storage_contract'])
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000
 assert m['executable_sha256']==bins['kernel_csc_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-kernel-csc-') and not work.exists() and r['cleanup']['removed']
 case_artifacts=json.loads((OUT/'case_artifacts.json').read_text());assert len(case_artifacts)==715
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=12,rng_configurations=rng['configurations'],rng_differences=rng['difference_groups'],composition_cases=236,cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('Kernel CSC audit PASS:',json.dumps(report))

if __name__=='__main__':main()
