"""Audit shared randomized SVD raw parity, retained checks and workspace cleanup."""
from pathlib import Path
import gzip,hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/randomized_qr'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==16 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 before=json.loads((OUT/'baseline.json').read_text());after=json.loads((OUT/'direct.json').read_text())
 assert before['input_sha256']==after['input_sha256'] and before['configurations']==after['configurations']==r['configurations']
 assert after['groups']==r['groups'] and after['configurations']==902
 fields=lambda data:{(d['index'],d['field']) for d in data['differences']}
 assert r['baseline_difference_groups']==len(fields(before)) and r['difference_groups']==len(fields(after))
 assert r['resolved_groups']==len(fields(before)-fields(after)) and r['new_groups']==len(fields(after)-fields(before))
 assert r['baseline_difference_groups']==130 and r['difference_groups']==82 and r['resolved_groups']==48 and r['new_groups']==0
 assert not any(d['field'] in ['s','normal','uniform','raw'] for d in after['differences'])
 binaries={Path(p).stem:v['sha256'] for p,v in package['binaries'].items()}
 assert after['executable_sha256']==binaries['reference_randomized_svd_public_driver']
 public=json.loads((OUT/'public.json').read_text())
 assert public['verification_complete'] and public['rng_continuations_exact'] and all(v['passed'] for v in public['checks'])
 assert public['fixtures']==after['configurations'] and public['executable_sha256']==after['executable_sha256']
 assert all(v['passed'] for v in public['nonunique_factor_certificates'])
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards['cases'])==12 and all(v['passed'] for v in guards['cases'])
 memory=json.loads((OUT/'memory.json').read_text());assert memory['passed'] and 0<memory['peak_bytes']<128*1024**2
 assert memory['n_rows']==50000 and memory['n_cols']==100000 and memory['executable_sha256']==binaries['randomized_svd_public_sparse_memory_probe']
 for path in ['truncated.json','truncated_invalid.json','pca/pca_solvers_checked.json','pca/pca_solvers_invalid_checked.json','minibatch/minibatch_dictionary.json']:
  checks=json.loads((OUT/path).read_text())['checks'];assert checks and all(v['passed'] for v in checks)
 for label in ['factor','kernel']:
  with gzip.open(OUT/(label+'.json.gz'),'rt') as f:data=json.load(f)
  assert data['configurations']==len(data['records'])
  assert all(not any(d in ['acceptance','abnormal_native_exit'] for d in v['differences']) for v in data['records'])
 qr=json.loads((OUT/'qr.json').read_text());assert qr['configurations']==210 and qr['groups']==630
 assert qr['difference_groups']==len(qr['differences'])==9
 assert all(d['case']['kind'] in ['rank_one','constant'] and min(d['case']['n'],d['case']['p'])>=33 for d in qr['differences'])
 assert qr['executable_sha256']==binaries['reference_economy_qr_driver']
 ranges=json.loads((OUT/'range.json').read_text());assert ranges['verification_complete'] and all(c['passed'] for c in ranges['checks'])
 with gzip.open(OUT/'factor_baseline.json.gz','rt') as f:old_factor=json.load(f)
 with gzip.open(OUT/'factor.json.gz','rt') as f:new_factor=json.load(f)
 assert old_factor['configurations']==new_factor['configurations']==1080 and old_factor['input_sha256']==new_factor['input_sha256']
 assert all(not any(d in ['acceptance','abnormal_native_exit'] for d in v['differences']) for v in old_factor['records'])
 factor_fields=lambda data:{(i,d.get('repeat',-1),d['field']) for i,v in enumerate(data['records']) for d in v['differences']}
 old_fields=factor_fields(old_factor);new_fields=factor_fields(new_factor)
 factor_changes=dict(baseline_failure_cases=len(old_factor['failures']),failure_cases=len(new_factor['failures']),baseline_difference_groups=len(old_fields),difference_groups=len(new_fields),resolved=sorted(old_fields-new_fields),new=sorted(new_fields-old_fields))
 assert factor_changes['baseline_failure_cases']==factor_changes['failure_cases']==162
 assert len(old_fields)==361 and len(new_fields)==392 and len(old_fields-new_fields)==14 and len(new_fields-old_fields)==45
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-qr-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 (OUT/'audit_report.json').write_text(json.dumps(dict(status='passed_with_recorded_source_differences',factor_changes=factor_changes,input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True),indent=2)+'\n')
 print('Randomized QR audit PASS:',len(inputs),'inputs;',len(evidence),'evidence files; raw and FactorAnalysis differences retained; workspace removed')
if __name__=='__main__':main()
