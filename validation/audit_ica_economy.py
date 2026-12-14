"""Audit ICA economy source hashes, numerical qualifications, and cleanup."""
from pathlib import Path
import gzip,hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ica_economy'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and r['status']=='validated_with_source_differences'
 assert len(package['tests'])==7 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 cases={name:json.loads((OUT/(name+'.json')).read_text()) for name in ['factors','models','state','guards']}
 with gzip.open(OUT/'function.json.gz','rt') as f:cases['function']=json.load(f)
 factors=cases['factors'];assert factors['configurations']==112 and factors['strict_parity'] and factors['differences']==[]
 models=cases['models'];assert models['configurations']==models['source_fits']==1536 and models['groups']==15360 and models['difference_groups']==len(models['differences'])==2314
 assert not any('native' in d['field'] for d in models['differences'])
 state=cases['state'];assert state['configurations']==864 and state['fits']==2592 and state['groups']==14688 and state['exact_rng'] and state['difference_groups']==len(state['differences'])==74
 assert all(d['field'] in ['sources','unmixing'] for d in state['differences'])
 function=cases['function'];assert function['configurations']==function['successful_fits']==2304 and function['groups']==11520 and function['failed_comparison_groups']==len(function['differences'])==154
 assert cases['guards']['count']==cases['guards']['source_rejections']==16
 drivers={'factors':'reference_ica_factor_driver','models':'reference_ica_economy_driver','state':'reference_fastica_state_driver','function':'reference_fastica_function_driver'}
 binaries={Path(k).stem:v['sha256'] for k,v in package['binaries'].items()}
 for name,driver in drivers.items():assert cases[name]['executable_sha256']==binaries[driver]
 assert len(r['memory'])==4 and {(m['algorithm'],m['whiten']) for m in r['memory']}=={(a,w) for a in [0,1] for w in [0,1]}
 assert all(m['features']==32768 and 0<m['peak_working_set_bytes']<256*1024**2 and m['avoided_feature_square_bytes']==8589934592 for m in r['memory'])
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ica-economy-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 result=dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('ICA audit PASS:',len(inputs),'inputs,',len(evidence),'evidence files; qualifications retained; workspace removed')
if __name__=='__main__':main()
