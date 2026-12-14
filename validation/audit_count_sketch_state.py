"""Independently audit CountSketch state/storage validation and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/count_sketch_state'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==8 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 bins={Path(path).stem:v['sha256'] for path,v in p['binaries'].items()}
 state=json.loads((OUT/'state.json').read_text())
 assert state['configurations']==1314 and state['fitted_stages']==2628 and state['groups']==21024
 assert state['exact_hashes_and_rng'] and state['global_numpy_rng_preserved'] and not state['sign_or_basis_substitution']
 assert state['status']=='passed' and state['sklearn']=='1.6.1' and state['nonfinite_groups']==1728
 assert state['difference_groups']==len(state['differences'])==sum(state['difference_counts'].values())==0
 assert all(sha(path)==h for path,h in state['inputs'].items()) and state['executable_sha256']==bins['reference_count_sketch_state']
 retained=json.loads((OUT/'retained.json').read_text());assert len(retained['checks'])==2950 and all(c['passed'] for c in retained['checks'])
 composition=json.loads((OUT/'composition.json').read_text());assert composition['status']=='passed' and not composition['failures'] and len(composition['cases'])==236
 assert all(sha(path)==h for path,h in composition['source_hashes'].items())
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards)==15 and all(g['passed'] for g in guards)
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000
 assert m['executable_sha256']==bins['count_sketch_state_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-count-sketch-state-') and not work.exists() and r['cleanup']['removed']
 cases=json.loads((OUT/'case_artifacts.json').read_text());assert len(cases)==711
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=8,state_configurations=state['configurations'],raw_differences=state['difference_groups'],composition_cases=236,case_artifacts=len(cases),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('CountSketch state/CSC audit PASS:',json.dumps(report))

if __name__=='__main__':main()
