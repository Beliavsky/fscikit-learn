"""Audit FactorAnalysis accepted noise initializers, qualified fits and cleanup."""
from pathlib import Path
import gzip,hashlib,json,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/factor_reductions'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());package=json.loads((OUT/'package_report.json').read_text())
 assert package['status']=='passed' and len(package['tests'])==10 and package['tests']==r['native_suites']
 inputs=dict(package['inputs'],**r['inputs']);assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(OUT/p)==h for p,h in r['evidence'].items())
 def packed(name):
  with gzip.open(OUT/(name+'.json.gz'),'rt') as f:return json.load(f)
 old=packed('baseline');new=packed('state')
 assert old['configurations']==new['configurations']==1080 and old['input_sha256']==new['input_sha256']
 assert len(old['failures'])==len(new['failures'])==162
 fields=lambda data:{(i,d.get('repeat',-1),d['field']) for i,v in enumerate(data['records']) for d in v['differences']}
 assert fields(old)==fields(new) and len(fields(new))==392 and not r['state']['resolved'] and not r['state']['new']
 for data in [old,new,packed('counts'),packed('variance')]:
  assert all(v.get('returncode',0)==0 for v in data['records'])
 counts=packed('counts');assert counts['configurations']==432 and len(counts['failures'])==36 and set(counts['field_failures'])=={'history'}
 variance=packed('variance');assert variance['configurations']==144 and len(variance['failures'])==14
 noise=json.loads((OUT/'noise.json').read_text())
 assert noise['configurations']==2160 and noise['groups']==17280 and noise['difference_groups']==len(noise['differences'])==980
 assert noise['max_scaled_finite_errors']['mean']==0 and not any(d['field']=='mean' for d in noise['differences'])
 assert sum(d['native_size']!=d['source_size'] for d in noise['differences'])==20
 assert all(not d['nonfinite_mismatch'] or d['native_size']!=d['source_size'] for d in noise['differences'])
 assert noise['sklearn']=='1.6.1' and noise['scipy']=='1.15.3'
 binaries={Path(p).stem:v['sha256'] for p,v in package['binaries'].items()}
 assert noise['executable_sha256']==binaries['reference_factor_noise_driver']
 for file,n in [('options/factor_options_checked.json',6564),('options/factor_options_invalid_checked.json',15)]:
  data=json.loads((OUT/file).read_text());assert len(data['checks'])==n and all(v['passed'] for v in data['checks'])
 acceptance=json.loads((OUT/'options/factor_options_acceptance_checked.json').read_text());assert acceptance['passed']
 assert all('noise variance must be nonnegative' in (OUT/(label+'.log')).read_text() for label in ['negative_noise','global_negative_noise'])
 economy=json.loads((OUT/'economy.json').read_text());assert economy['configurations']==480 and len(economy['failures'])==150 and all(v['returncode']==0 for v in economy['records'])
 memory=json.loads((OUT/'memory.json').read_text());assert memory['status']=='passed' and len(memory['measurements'])==4
 assert memory['executable_sha256']==binaries['reference_factor_economy_driver']
 assert all(v['passed'] and v['config']['p']==32768 and 0<v['peak_working_set_bytes']<128*1024**2 for v in memory['measurements'])
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-factor-reductions-')
 assert r['cleanup']['removed'] and not work.exists()
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_report.json'}
 (OUT/'audit_report.json').write_text(json.dumps(dict(status='passed_with_recorded_source_differences',input_hashes=len(inputs),evidence_hashes=evidence,auditor_sha256=sha(__file__),cleanup_confirmed=True),indent=2)+'\n')
 print('Factor noise/reductions audit PASS:',len(inputs),'inputs;',len(evidence),'evidence files; numerical differences retained; workspace removed')
if __name__=='__main__':main()
