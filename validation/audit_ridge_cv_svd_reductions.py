"""Independent RidgeCV raw/baseline, retained contracts, memory and cleanup audit."""
from pathlib import Path
import collections,hashlib,json,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ridge_cv_svd_reductions'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==17 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 original=subprocess.check_output(['git','show',p['baseline']['commit']+':src/sklearn_weighted_linear.f90'],cwd=ROOT)
 assert hashlib.sha256(original).hexdigest()==p['baseline']['source_sha256']
 bins={Path(path).stem:data['sha256'] for path,data in p['binaries'].items()};old={Path(path).stem:data['sha256'] for path,data in p['baseline']['binaries'].items()}
 raw=json.loads((OUT/'raw.json').read_text());assert raw['configurations']==908 and raw['accepted']==692 and len(raw['source_rejections'])==216 and not raw['sign_or_basis_substitution']
 assert all(sha(path)==h for path,h in raw['inputs'].items())
 assert raw['binaries']==dict(current=bins['reference_ridge_cv_economy'],baseline=old['reference_ridge_cv_economy'])
 current=raw['records']['current'];baseline=raw['records']['baseline'];assert not current['rejections'] and current['groups']==6228
 assert baseline['groups']==9*(692-len(baseline['rejections']))
 for label,record in raw['records'].items():
  assert record['difference_groups']==len(record['differences'])==sum(record['difference_counts'].values())
  assert record['difference_counts']==dict(collections.Counter(d['field'] for d in record['differences']))
  assert len(record['source_rejection_outcomes'])==216 and not any(v['native_accepted'] for v in record['source_rejection_outcomes'])
  assert r['raw'][label]=={key:record[key] for key in ['groups','difference_groups','difference_counts']}
 keys=lambda label:{(d['index'],d['field']) for d in raw['records'][label]['differences']}
 common={i for i in range(908) if i not in {v['index'] for v in baseline['rejections']} and i not in {v['index'] for v in raw['source_rejections']}}
 new={v for v in keys('current') if v[0] in common};before=keys('baseline')
 expected=dict(resolved=sorted(before-new),introduced=sorted(new-before),retained=sorted(new&before),newly_accepted=[v['index'] for v in baseline['rejections']])
 assert raw['changes']=={k:[list(v) if isinstance(v,tuple) else v for v in values] for k,values in expected.items()} and r['changes']==raw['changes']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ridge-cv-svd-reductions-') and not work.exists() and r['cleanup']['removed']
 artifacts=json.loads((OUT/'case_artifacts.json').read_text());assert len(artifacts)==32
 for name in ['gcv_mode','weights','scoring','results']:
  reports={version:json.loads((OUT/(name+'_'+version+'.json')).read_text()) for version in ['baseline','current']}
  assert reports['baseline']['cases']==reports['current']['cases'] and reports['baseline']['groups']==reports['current']['groups'] and reports['baseline']['matching_rejections']==reports['current']['matching_rejections']
  for version,report in reports.items():
   label=name+'_'+version;subset={path:v for path,v in artifacts.items() if Path(path).parts[0]==label};assert len(subset)==4
   assert all(len(v['sha256'])==64 and v['bytes']>0 for v in subset.values())
   if name=='weights':
    folder=Path(report['data_directory']);hashes={str(folder/'input.txt'):report['input_sha256'],str(folder/'output.txt'):report['output_sha256'],str(folder/'source_cases.json'):report['source_cases_sha256']}
    assert sha(report['reference_source'])==report['reference_sha256']
   else:hashes=report['artifacts']
   for path,h in hashes.items():assert artifacts[str(Path(path).relative_to(work))]['sha256']==h
  keys=lambda version:{(v['case'],v['field']) for v in reports[version]['failures']}
  change=dict(resolved=sorted(keys('baseline')-keys('current')),introduced=sorted(keys('current')-keys('baseline')),retained=sorted(keys('current')&keys('baseline')))
  summary=r['retained'][name];assert summary['changes']=={k:[list(v) for v in values] for k,values in change.items()}
  assert summary['cases']==reports['current']['cases'] and summary['groups']==reports['current']['groups'] and summary['current_differences']==len(reports['current']['failures']) and summary['baseline_differences']==len(reports['baseline']['failures'])
 larger=json.loads((OUT/'larger.json').read_text());assert larger['configurations']==432 and larger['accepted']==360 and len(larger['source_rejections'])==72 and not larger['sign_or_basis_substitution']
 assert all(sha(path)==h for path,h in larger['inputs'].items()) and larger['binaries']==raw['binaries']
 for label,record in larger['records'].items():
  assert record['groups']==3240 and not record['rejections']
  assert len(record['source_rejection_outcomes'])==72 and not any(v['native_accepted'] for v in record['source_rejection_outcomes'])
  assert record['difference_groups']==len(record['differences'])==sum(record['difference_counts'].values())
  assert record['difference_counts']==dict(collections.Counter(d['field'] for d in record['differences']))
  assert r['larger'][label]=={key:record[key] for key in ['groups','difference_groups','difference_counts']}
 lkeys=lambda label:{(d['index'],d['field']) for d in larger['records'][label]['differences']}
 lnew=lkeys('current');lold=lkeys('baseline')
 lchange=dict(resolved=sorted(lold-lnew),introduced=sorted(lnew-lold),retained=sorted(lnew&lold),newly_accepted=[])
 assert larger['changes']=={k:[list(v) for v in values] for k,values in lchange.items()} and r['larger_changes']==larger['changes']
 flag=r['baseline_ieee'];assert flag['expected_failure'] and flag['returncode']!=0 and flag['source_sha256']==p['inputs'][str(ROOT/'test/test_ridge_cv_svd_ieee.f90')]
 assert all(len(flag[key])==64 for key in ['source_sha256','executable_sha256','kernel_sha256']) and 'test_ridge_cv_svd_ieee' in bins
 diagnostic=(OUT/'baseline_ieee.log').read_text();assert flag['diagnostic'] in diagnostic and 'fscikit-learn:' in diagnostic and 'SIGFPE' not in diagnostic
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_feature_square_bytes']==8589934592 and m['executable_sha256']==bins['ridge_cv_economy_memory_probe']
 assert r['status']==('validated_with_recorded_raw_differences' if current['difference_groups'] or larger['records']['current']['difference_groups'] or any(v['current_differences'] for v in r['retained'].values()) else 'passed')
 result=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=17,configurations=908,raw_current_differences=current['difference_groups'],raw_baseline_differences=baseline['difference_groups'],changes={key:len(value) for key,value in raw['changes'].items()},retained=r['retained'],larger_differences={k:v['difference_groups'] for k,v in larger['records'].items()},larger_changes={k:len(v) for k,v in larger['changes'].items()},baseline_ieee_expected_failure=flag['expected_failure'],case_artifacts=len(artifacts),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print('Dense RidgeCV reduction audit PASS:',json.dumps(result))

if __name__=='__main__':main()
