"""Audit checked dictionary initialization, sparse projections and cleanup evidence."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/dictionary_economy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==8 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 direct=json.loads((OUT/'direct.json').read_text())
 assert direct['configurations']==1020 and direct['groups']==5460
 assert direct['difference_groups']==len(direct['differences'])==32
 assert all(d['field'] in ['components','query','inverse','transform'] for d in direct['differences'])
 assert direct['max_scaled_errors']['metadata']==0
 assert not any(d['case']['operation']=='initialization' for d in direct['differences'])
 binaries={Path(p).stem:v['sha256'] for p,v in package['binaries'].items()}
 assert direct['executable_sha256']==binaries['reference_dictionary_economy_driver']
 for file,count in [('retained/legacy_rng.json',28),('retained/dictionary_learning.json',744),('minibatch/minibatch_dictionary.json',3468)]:
  checks=json.loads((OUT/file).read_text())['checks'];assert len(checks)==count and all(c['passed'] for c in checks)
 functions=json.loads((OUT/'functions.json').read_text())
 assert functions['configurations']==3512 and functions['groups']==17560
 assert functions['direct_groups']==17545 and functions['certificate_groups']==15
 assert functions['executable_sha256']==binaries['reference_dictionary_functions_driver']
 assert r['rejection_guards']==25
 assert len(r['memory'])==2 and {m['mode'] for m in r['memory']}=={0,1}
 for m in r['memory']:
  assert 0<m['peak_working_set_bytes']<256*1024**2 and m['max_scaled_error']<3.e-7
  assert m['features' if m['mode']==0 else 'components']==32768
  assert m['former_square_bytes']==8*32768**2
 work=Path(r['cleanup']['workspace']).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-dictionary-economy-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 result=dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Dictionary economy audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; numerical differences retained; workspace removed')
if __name__=='__main__':main()
