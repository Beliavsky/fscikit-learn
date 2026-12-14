"""Audit Nystroem real degrees, query lifecycle, baseline and cleanup."""
from pathlib import Path
import hashlib,json,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/nystroem_degree'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==9 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 old_source=subprocess.check_output(['git','show',p['baseline']['commit']+':src/sklearn_kernel_approximation.f90'],cwd=ROOT)
 assert hashlib.sha256(old_source).hexdigest()==p['baseline']['source_sha256']
 bins={Path(path).stem:v['sha256'] for path,v in p['binaries'].items()};old={Path(path).stem:v['sha256'] for path,v in p['baseline']['binaries'].items()}
 raw=json.loads((OUT/'raw.json').read_text());assert raw['sklearn']=='1.6.1' and not raw['sign_or_basis_substitution']
 assert all(sha(path)==h for path,h in raw['source_and_validator_hashes'].items())
 for storage,driver in [('dense','reference_nystroem_driver'),('csr','reference_nystroem_csr_driver')]:
  for label,hashes in [('baseline',old),('current',bins)]:
   data=raw['records'][storage+'_'+label]
   assert data['configurations']==(408 if storage=='dense' else 870)
   assert data['groups']==(5712 if storage=='dense' else 14790)
   assert data['difference_groups']==len(data['differences'])==sum(data['difference_counts'].values())
   assert data['executable_sha256']==hashes[driver]
  key=lambda d:(d['index'],d['field'])
  before={key(d) for d in raw['records'][storage+'_baseline']['differences']};after={key(d) for d in raw['records'][storage+'_current']['differences']}
  change=raw['changes'][storage];assert change['resolved']==len(before-after) and change['new']==len(after-before) and change['retained']==len(before&after)
  retained=json.loads((OUT/('retained_'+storage+'.json')).read_text())
  assert retained['fixtures']==raw['records'][storage+'_current']['configurations'] and all(c['passed'] for c in retained['checks']) and all(c['passed'] for c in retained['rejections'])
  assert len(retained['checks'])==(5760 if storage=='dense' else 15018)
  assert len(retained['rejections'])==(30 if storage=='dense' else 29)
  assert all(d['field'] in ['normalization','norm_gram'] and not retained['regular'][d['index']] for d in raw['records'][storage+'_current']['differences'])
  assert change['new']==0
  assert change['resolved']==(0 if storage=='dense' else 84)
  assert raw['records'][storage+'_baseline']['difference_groups']==(3 if storage=='dense' else 306)
  assert raw['records'][storage+'_current']['difference_groups']==(3 if storage=='dense' else 222)
 degree=json.loads((OUT/'degree.json').read_text())
 assert degree['configurations']==1020 and degree['accepted']+degree['rejected']==1020
 assert degree['accepted']==900 and degree['rejected']==120
 assert degree['groups']==3600 and degree['nonfinite_groups']==162
 assert degree['status']=='passed' and degree['difference_groups']==0
 assert degree['difference_groups']==len(degree['differences'])==sum(degree['difference_counts'].values())
 for path,h in degree['inputs'].items():
  if path in p['binaries']:assert h==p['binaries'][path]['sha256']
  else:assert sha(path)==h
 assert not degree['sign_or_basis_substitution']
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000
 assert m['executable_sha256']==bins['nystroem_lapack_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-nystroem-degree-') and not work.exists() and r['cleanup']['removed']
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=9,baseline_commit=p['baseline']['commit'],raw_differences={key:value['difference_groups'] for key,value in raw['records'].items()},cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('Nystroem real-degree audit PASS:',json.dumps(report))

if __name__=='__main__':main()
