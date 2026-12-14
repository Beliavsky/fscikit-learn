"""Independently audit Fourier RNG evidence, retained checks and cleanup."""
from pathlib import Path
import hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/fourier_rng'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==12 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 bins={Path(path).stem:v['sha256'] for path,v in p['binaries'].items()}
 rng=json.loads((OUT/'rng.json').read_text())
 assert rng['configurations']==2637 and rng['fitted_stages']==5274 and rng['groups']==42192
 assert rng['exact_rng'] and rng['global_numpy_rng_preserved'] and not rng['sign_or_basis_substitution']
 assert rng['status']=='passed' and rng['nonfinite_groups']==48
 assert rng['difference_groups']==len(rng['differences'])==sum(rng['difference_counts'].values())==0
 assert rng['sampler_pairs']=={'0':666,'1':657,'2':657,'3':657}
 assert all(sha(path)==h for path,h in rng['inputs'].items()) and rng['executable_sha256']==bins['reference_fourier_rng']
 rbf=json.loads((OUT/'rbf.json').read_text());assert rbf['fixtures']==1064 and len(rbf['checks'])==8512 and len(rbf['rejections'])==33 and rbf['source_nonfinite_values']==522 and all(c['passed'] for c in rbf['checks']) and all(c['passed'] for c in rbf['rejections'])
 for path,h in rbf['hashes'].items():
  if path in p['binaries']:assert h==p['binaries'][path]['sha256']
  else:assert sha(path)==h
 chi2=json.loads((OUT/'chi2.json').read_text());assert len(chi2['checks'])==204 and all(c['passed'] for c in chi2['checks'])
 composition=json.loads((OUT/'composition.json').read_text());assert composition['status']=='passed' and not composition['failures'] and len(composition['cases'])==236
 assert all(sha(path)==h for path,h in composition['source_hashes'].items())
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards)==12 and all(g['passed'] for g in guards)
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000
 assert m['executable_sha256']==bins['fourier_rng_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-fourier-rng-') and not work.exists() and r['cleanup']['removed']
 case_artifacts=json.loads((OUT/'case_artifacts.json').read_text());assert len(case_artifacts)==715
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=12,rng_configurations=rng['configurations'],rng_differences=rng['difference_groups'],composition_cases=236,cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('Fourier RNG audit PASS:',json.dumps(report))

if __name__=='__main__':main()
