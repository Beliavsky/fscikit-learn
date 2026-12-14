"""Audit shared randomized SVD raw parity, retained checks and workspace cleanup."""
from pathlib import Path
import gzip,hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/randomized_economy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==15 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 before=json.loads((OUT/'baseline.json').read_text());after=json.loads((OUT/'direct.json').read_text())
 assert before['input_sha256']==after['input_sha256'] and before['configurations']==after['configurations']==r['configurations']
 assert after['groups']==r['groups'] and after['configurations']==902
 fields=lambda data:{(d['index'],d['field']) for d in data['differences']}
 assert r['baseline_difference_groups']==len(fields(before)) and r['difference_groups']==len(fields(after))
 assert r['resolved_groups']==len(fields(before)-fields(after)) and r['new_groups']==len(fields(after)-fields(before))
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
 baseline=json.loads((OUT/'factor_baseline_report.json').read_text())
 assert all(sha(p)==h for p,h in baseline['inputs'].items())
 with gzip.open(OUT/'factor_baseline.json.gz','rt') as f:old=json.load(f)
 with gzip.open(OUT/'factor.json.gz','rt') as f:new=json.load(f)
 assert old['input_sha256']==new['input_sha256'] and old['configurations']==new['configurations']==1080
 assert len(old['failures'])==len(new['failures'])==162
 factor_fields=lambda data:{(i,d.get('repeat',-1),d['field']) for i,v in enumerate(data['records']) for d in v['differences']}
 assert list(map(list,sorted(factor_fields(old)-factor_fields(new))))==baseline['resolved_groups']
 assert list(map(list,sorted(factor_fields(new)-factor_fields(old))))==baseline['new_groups']
 assert len(baseline['resolved_groups'])==16 and len(baseline['new_groups'])==19
 assert old['inputs_sha256'][str(ROOT/'src/sklearn_factor_analysis.f90')]==sha(ROOT/'src/sklearn_factor_analysis.f90')
 baseline_work=Path(baseline['cleanup']['workspace']).resolve()
 assert baseline_work.parent==Path(tempfile.gettempdir()).resolve() and baseline_work.name.startswith('fsklearn-randomized-factor-')
 assert baseline['cleanup']['removed'] and not baseline_work.exists()
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-economy-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 (OUT/'audit_report.json').write_text(json.dumps(dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True),indent=2)+'\n')
 print('Randomized economy audit PASS:',len(inputs),'inputs;',len(evidence),'evidence files; raw differences retained; workspace removed')
if __name__=='__main__':main()
