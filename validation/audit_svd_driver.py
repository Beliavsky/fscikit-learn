"""Audit attributed gesvd implementation, API grids, retained defaults and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/svd_driver'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==16 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 provenance=json.loads((ROOT/'vendor/lapack-svd/GESVD-PROVENANCE.json').read_text())
 assert provenance['upstream']['version']=='3.12.0' and provenance['upstream']['sha256']=='eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b'
 assert hashlib.sha256((ROOT/provenance['local']).read_text().encode()).hexdigest()==provenance['adapted_sha256_normalized_lf']
 assert sha(ROOT/'vendor/lapack-svd/LICENSE')==provenance['license_sha256'] and len(provenance['dependencies'])==17
 binaries={Path(p).stem:v['sha256'] for p,v in package['binaries'].items()}
 backend=json.loads((OUT/'backend.json').read_text());assert backend['configurations']==294 and backend['groups']==1176 and backend['structural_checks_passed']
 assert backend['executable_sha256']==binaries['reference_svd_driver_backend']
 assert backend['difference_groups']==len(backend['differences']) and backend['max_scaled_reconstruction']<3.e-10
 for name in ['gesdd','gesvd']:
  data=json.loads((OUT/(name+'.json')).read_text())
  assert data['driver']==name and data['configurations']==902 and data['groups']==4290 and data['structural_checks_passed']
  assert data['executable_sha256']==binaries['reference_randomized_svd_driver']
  assert data['difference_groups']==len(data['differences'])
  assert all(d['field'] in ['u','vt'] for d in data['differences'])
  if name=='gesdd':assert data['difference_groups']==82
  memory=json.loads((OUT/(name+'_csr_memory.json')).read_text())
  assert memory['passed'] and 0<memory['peak_bytes']<128*1024**2 and memory['n_rows']==50000 and memory['n_cols']==100000
  probe='randomized_svd_public_sparse_memory_probe' if name=='gesdd' else 'randomized_svd_gesvd_memory_probe'
  assert memory['executable_sha256']==binaries[probe]
 retained=json.loads((OUT/'retained.json').read_text());assert retained['fixtures']==902 and retained['comparison_groups']==6894 and retained['rng_continuations_exact']
 assert all(v['passed'] for v in retained['checks'])
 assert len(json.loads((OUT/'guards.json').read_text()))==5 and all(v['passed'] for v in json.loads((OUT/'guards.json').read_text()))
 assert len(json.loads((OUT/'retained_guards.json').read_text())['cases'])==12
 for file in ['pca/pca_solvers_checked.json','pca/pca_solvers_invalid_checked.json','truncated.json','truncated_invalid.json']:
  checks=json.loads((OUT/file).read_text())['checks'];assert checks and all(c['passed'] for c in checks)
 assert len(r['wide'])==4 and {(v['driver'],v['n'],v['p']) for v in r['wide']}=={(d,n,p) for d in ['gesdd','gesvd'] for n,p in [(8,32768),(32768,8)]}
 assert all(0<v['peak_working_set_bytes']<128*1024**2 and v['reconstruction_max_error']<3.e-10 for v in r['wide'])
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-svd-driver-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 (OUT/'audit_report.json').write_text(json.dumps(dict(status='passed_with_recorded_source_factor_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),attribution_confirmed=True,cleanup_confirmed=True),indent=2)+'\n')
 print('SVD driver audit PASS:',len(inputs),'inputs;',len(evidence),'evidence files; attribution verified; factor differences retained; workspace removed')
if __name__=='__main__':main()
