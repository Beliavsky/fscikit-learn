"""Audit projection state, sparse storage, retained inverses and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/projection_csc'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert r['status']=='passed'
 assert p['status']=='passed' and len(p['tests'])==8 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 bins={Path(path).stem:v['sha256'] for path,v in p['binaries'].items()}
 state=json.loads((OUT/'state.json').read_text())
 assert state['configurations']==2772 and state['fitted_stages']==5544 and state['groups']==60984
 assert state['exact_components_storage_and_rng'] and state['global_numpy_rng_preserved'] and not state['sign_or_basis_substitution']
 assert state['difference_groups']==len(state['differences'])==sum(state['difference_counts'].values())
 assert state['status']=='passed' and state['difference_groups']==0
 assert all(d['field'] in ['train','query','inverse'] for d in state['differences'])
 assert all(sha(path)==h for path,h in state['inputs'].items()) and state['executable_sha256']==bins['reference_projection_csc']
 assert set(r['retained'])=={'seeded_dense_components','seeded_sparse_components','csr_dense_components','csr_sparse_components'}
 for label in r['retained']:
  retained=json.loads((OUT/(label+'.json')).read_text())
  assert retained['fixtures']==(808 if label.startswith('seeded_') else 800)
  assert len(retained['checks'])=={'seeded_dense_components':6464,'seeded_sparse_components':9360,'csr_dense_components':13600,'csr_sparse_components':16000}[label]
  assert len(retained['rejections'])==(43 if label.startswith('seeded_') else 44)
  assert all(c['passed'] for c in retained['checks']) and all(c['passed'] for c in retained['rejections'])
  assert r['retained'][label]==dict(fixtures=retained['fixtures'],checks=len(retained['checks']),rejections=len(retained['rejections']))
  for path,h in retained['hashes'].items():
   if path in p['binaries']:assert h==p['binaries'][path]['sha256']
   else:assert sha(path)==h
 assert r['compositions']==dict(projection_composition=728,kernel_composition=236)
 for label in r['compositions']:
  report=json.loads((OUT/(label+'.json')).read_text());assert report['status']=='passed' and not report['failures']
  assert len(report['cases'])==r['compositions'][label]
  assert all(sha(path)==h for path,h in report['source_hashes'].items())
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards)==18 and all(g['passed'] for g in guards)
 assert {(g['kind'],g['mode']) for g in guards}=={(kind,mode) for kind in [0,1] for mode in range(9)}
 assert sum(g['native_storage_contract'] for g in guards)==4
 assert all(g['source_error'] in ['ValueError','NotFittedError'] for g in guards if not g['native_storage_contract'])
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000 and m['avoided_dense_components_bytes']==102400000
 assert m['executable_sha256']==bins['projection_csc_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-projection-csc-') and not work.exists() and r['cleanup']['removed']
 cases=json.loads((OUT/'case_artifacts.json').read_text());assert len(cases)==2894
 for label,count in r['compositions'].items():
  artifacts={path:data for path,data in cases.items() if Path(path).parts[0]==label}
  assert len(artifacts)==3*count+1
  assert sum(path.endswith('_source.txt') for path in artifacts)==count
  assert sum(path.endswith('_actual.txt') for path in artifacts)==count
  assert all(len(data['sha256'])==64 and data['bytes']>0 for data in artifacts.values())
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=8,state_configurations=state['configurations'],raw_differences=state['difference_groups'],compositions=r['compositions'],case_artifacts=len(cases),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('Projection CSC audit PASS:',json.dumps(report))

if __name__=='__main__':main()
