"""Audit IncrementalPCA economy state, storage, probability and cleanup evidence."""
from pathlib import Path
import gzip,hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ipca_economy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==11 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 direct=json.loads((OUT/'direct.json').read_text());assert direct['configurations']==504 and direct['states']==1008 and direct['groups']==11088
 assert direct['difference_groups']==len(direct['differences'])==163
 assert all(d['field'] in ['components','train','query','inverse'] for d in direct['differences'])
 assert direct['max_scaled_errors']['mean']==direct['max_scaled_errors']['var']==direct['max_scaled_errors']['metadata']==0
 binaries={Path(p).stem:v['sha256'] for p,v in package['binaries'].items()};assert direct['executable_sha256']==binaries['reference_ipca_economy_driver']
 retained=json.loads((OUT/'retained.json').read_text());assert len(retained['checks'])==r['retained_groups']==264 and all(c['passed'] for c in retained['checks'])
 with gzip.open(OUT/'boundary.json.gz','rt') as f:boundary=json.load(f)
 assert boundary['configurations']==192 and len(boundary['failures'])==16
 bad=[b for b in boundary['records'] if b['differences']]
 assert all(b['config']['dataset']=='offset' and b['config']['w']==1 and set(b['differences'])<= {'query','train'} for b in bad)
 csc=json.loads((OUT/'csc.json').read_text());assert csc['configurations']==960 and csc['accepted']==768 and csc['rejected']==192 and csc['strict_parity'] and not csc['failures']
 assert csc['executable_sha256']==binaries['reference_incremental_csc_driver']
 probability=json.loads((OUT/'probability_fit.json').read_text());assert probability['configurations']==144 and not probability['failures'] and all(v['passed'] for v in probability['records'])
 assert len(r['memory'])==4 and {(m['mode'],m['whiten']) for m in r['memory']}=={(mode,w) for mode in [0,1] for w in [False,True]}
 assert all(m['features']==32768 and 0<m['peak_working_set_bytes']<256*1024**2 for m in r['memory'])
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ipca-economy-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 result=dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print('IPCA audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; numerical differences retained; workspace removed')
if __name__=='__main__':main()
