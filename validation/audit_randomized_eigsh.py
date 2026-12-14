"""Independently audit randomized eigensolver input/evidence hashes and scope."""
from pathlib import Path
import hashlib,json,tempfile,sysconfig
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/randomized_eigsh'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==7 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 bins={Path(path).stem:value['sha256'] for path,value in p['binaries'].items()}
 raw=json.loads((OUT/'raw.json').read_text())
 assert raw['structural_checks_passed'] and raw['configurations']==850 and raw['groups']==2561
 assert raw['difference_groups']==len(raw['differences'])==r['raw_difference_groups']
 assert len(raw['differences'])==390
 assert all(d['field'] in ['values','vectors'] and d['case']['kind'] in ['rank_one','repeated','opposite_repeated'] for d in raw['differences'])
 assert all(raw['max_scaled_errors'][name]==0 for name in ['normal','uniform','raw'])
 assert raw['source_sha256']==sha(Path(sysconfig.get_paths()['purelib'])/'sklearn/utils/extmath.py')
 assert raw['sklearn']=='1.6.1' and raw['executable_sha256']==bins['reference_randomized_eigsh']
 for name in ['kernel_randomized','kernel_sparse']:
  data=json.loads((OUT/(name+'.json')).read_text());assert not data['failures']
  assert data['configurations']==(274 if name=='kernel_randomized' else 216)
 guards=json.loads((OUT/'guards.json').read_text());assert len(guards)==9 and all(g['passed'] for g in guards)
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_bytes']==20000000000
 assert m['executable_sha256']==bins['randomized_eigsh_memory_probe']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-eigsh-') and not work.exists() and r['cleanup']['removed']
 report=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=7,configurations=raw['configurations'],raw_differences=raw['difference_groups'],cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(report,indent=2)+'\n');print('Randomized eigensolver audit PASS:',json.dumps(report))

if __name__=='__main__':main()
