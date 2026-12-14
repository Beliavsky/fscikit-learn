"""Audit retained QDA evidence without rebuilding or retaining executables."""
from pathlib import Path
import hashlib, json, tempfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/qda_storage'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    report=json.loads((OUT/'report.json').read_text())
    package=json.loads((OUT/'package_report.json').read_text())
    required={'test_qda_storage','test_qda_svd','test_discriminant_priors','test_discriminant_svd','test_discriminant_eigen','test_discriminant_auto','test_discriminant_composition','test_discriminant_dummy_kernel'}
    assert package['status']==report['status']=='passed'
    assert set(package['tests'])==set(report['native_suites'])==required
    inputs=dict(package['inputs'],**report['inputs'])
    assert all(sha(p)==h for p,h in inputs.items())
    assert all(report['binaries'][Path(p).stem]==b['sha256'] for p,b in package['binaries'].items())
    for name,count,groups,rejections in [('full_rank',810,11340,162),('all_cases',3240,45360,648)]:
        p=OUT/(name+'.json');r=json.loads(p.read_text());summary=report['comparisons'][name]
        assert sha(p)==summary['report_sha256']
        assert r['configurations']==r['successful_fits']==count and len(r['inventory'])==count
        assert r['groups']==groups and r['source_query_rejections']==rejections
        assert r['failed_comparison_groups']==0 and r['differences']==[] and r['strict_parity']
        assert r['source_sha256']==sha(ROOT/'src/sklearn_discriminant_analysis.f90')
        assert r['validator_sha256']==sha(ROOT/'validation/compare_qda_svd.py')
        assert r['executable_sha256']==report['binaries']['reference_qda_svd_driver']
    wide=report['memory'][1]
    assert wide['features']==32768 and wide['class_directions']==4
    assert 0<wide['peak_working_set_bytes']<256*1024**2
    assert wide['avoided_covariance_and_precision_bytes']==34359738368
    work=Path(report['cleanup']['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-qda-storage-')
    assert report['cleanup']['removed'] and not work.exists()
    evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
    result=dict(status='passed',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
    (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('QDA audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; owned build removed')
if __name__=='__main__':main()
