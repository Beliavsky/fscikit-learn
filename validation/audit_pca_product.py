"""Audit current PCA economy evidence and confirm owned-build cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/pca_product'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==len(r['native_suites'])==10 and p['tests']==r['native_suites']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(f)==h for f,h in inputs.items())
 assert all(sha(OUT/f)==h for f,h in r['evidence'].items())
 d=json.loads((OUT/'direct.json').read_text())
 assert d['configurations']==d['source_fits']==768 and d['comparison_groups']==9216
 assert d['difference_groups']==len(d['differences'])==72 and not d['strict_parity']
 assert all(x['field'] in ['components','fit','train','query','inverse'] for x in d['differences'])
 assert d['executable_sha256']==next(v['sha256'] for k,v in p['binaries'].items() if Path(k).stem=='reference_pca_economy_driver')
 retained=json.loads((OUT/'pca_solvers_checked.json').read_text())
 assert retained['fixtures']==686 and retained['core_fixtures']==380 and len(retained['checks'])==11578
 guards=json.loads((OUT/'pca_solvers_invalid_checked.json').read_text());assert len(guards['checks'])==13 and all(c['passed'] for c in guards['checks'])
 products=json.loads((OUT/'products.json').read_text())
 assert products['status']=='passed' and products['configurations']==products['exact_means']==2800 and products['exact_products']==2548
 assert len(products['rounding_differences'])==252 and products['max_scaled_error']<3.e-13
 if 'baseline_comparison' in r:
  assert r['baseline_comparison']['before']==87 and r['baseline_comparison']['after']==72 and r['baseline_comparison']['resolved']==15 and r['baseline_comparison']['new']==0
 assert products['executable_sha256']==next(v['sha256'] for k,v in p['binaries'].items() if Path(k).stem=='reference_pca_product_driver')
 assert products['validator_sha256']==sha(ROOT/'validation/compare_pca_product.py')
 if 'baseline_comparison' in r:
  baseline=ROOT/'validation/results/pca_economy/direct.json'
  assert sha(baseline)==r['baseline_comparison']['baseline_sha256']
  old=json.loads(baseline.read_text());assert old['input_sha256']==d['input_sha256'] and old['source_sha256']==d['source_sha256']
  key=lambda x:json.dumps([x['case'],x['field']],sort_keys=True)
  before={key(x) for x in old['differences']};after={key(x) for x in d['differences']}
  assert len(before-after)==15 and not after-before
 assert len(r['memory'])==6
 assert {(m['solver'],m['whiten']) for m in r['memory']}=={(s,w) for s in ['full','randomized','auto'] for w in [False,True]}
 assert all(m['features']==32768 and 0<m['peak_working_set_bytes']<256*1024**2 and m['avoided_square_workspace_bytes']==8589934592 for m in r['memory'])
 work=Path(r['cleanup']['workspace']).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-pca-product-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(f.relative_to(OUT)):sha(f) for f in OUT.rglob('*') if f.is_file() and f.name!='audit_report.json'}
 result=dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('PCA audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; 72 Source differences retained; workspace removed')
if __name__=='__main__':main()
