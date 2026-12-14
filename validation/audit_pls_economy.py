"""Audit current PLSSVD economy evidence, qualifications and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/pls_economy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==7 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 direct=json.loads((OUT/'direct.json').read_text())
 assert direct['configurations']==588 and direct['groups']==6468 and direct['difference_groups']==len(direct['differences'])==202
 assert all(d['field'] in ['x_weights','y_weights','fit_x','fit_y','query_x','query_y'] for d in direct['differences'])
 assert not any(d['case']['kind'] in ['zero_x','zero_y'] for d in direct['differences'])
 assert direct['executable_sha256']==next(v['sha256'] for p,v in package['binaries'].items() if Path(p).stem=='reference_pls_economy_driver')
 retained=json.loads((OUT/'retained.json').read_text());assert r['retained_groups']==len(retained['checks'])==760 and all(c['passed'] for c in retained['checks'])
 vector=json.loads((OUT/'vector_source.json').read_text());assert vector['configurations']==360 and vector['accepted']==200 and len(vector['rejected'])==160
 assert len(r['rejection_guards'])==160 and {g['input_sha256'] for g in r['rejection_guards']}=={v['sha256'] for v in vector['rejected']}
 log=(OUT/'vector.log').read_text();assert 'cross vector Source passed' in log and '3168' in log
 assert len(r['memory'])==4 and {(m['orientation'],m['scale']) for m in r['memory']}=={(o,s) for o in ['wide_y','wide_x'] for s in [False,True]}
 assert all(0<m['peak_working_set_bytes']<256*1024**2 and max(m['features'],m['targets'])==32768 for m in r['memory'])
 assert all(m['former_target_square_bytes']==8589934592 for m in r['memory'] if m['orientation']=='wide_y')
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-pls-economy-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 result=dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print('PLS audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; 202 Source differences retained; workspace removed')
if __name__=='__main__':main()
