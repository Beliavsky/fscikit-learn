"""Independent RidgeCV raw/baseline, retained contracts, memory and cleanup audit."""
from pathlib import Path
import collections,hashlib,json,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ridge_cv_leverage'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 r=json.loads((OUT/'report.json').read_text());p=json.loads((OUT/'package_report.json').read_text())
 assert p['status']=='passed' and len(p['tests'])==22 and r['native_suites']==p['tests']
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 original=subprocess.check_output(['git','show',p['baseline']['commit']+':src/sklearn_sparse_ridge_cv.f90'],cwd=ROOT)
 assert hashlib.sha256(original).hexdigest()==p['baseline']['source_sha256']
 bins={Path(path).stem:data['sha256'] for path,data in p['binaries'].items()};old={Path(path).stem:data['sha256'] for path,data in p['baseline']['binaries'].items()}
 raw=json.loads((OUT/'raw.json').read_text());assert raw['configurations']==1528 and raw['accepted']==1292 and len(raw['source_rejections'])==236 and not raw['sign_or_basis_substitution']
 assert all(sha(path)==h for path,h in raw['inputs'].items())
 assert raw['binaries']==dict(current=bins['reference_ridge_cv_evr'],baseline=old['reference_ridge_cv_evr'])
 current=raw['records']['current'];baseline=raw['records']['baseline'];assert not current['rejections'] and current['groups']==11628
 assert baseline['groups']==9*(1292-len(baseline['rejections']))
 for label,record in raw['records'].items():
  assert record['difference_groups']==len(record['differences'])==sum(record['difference_counts'].values())
  assert record['difference_counts']==dict(collections.Counter(d['field'] for d in record['differences']))
  assert len(record['source_rejection_outcomes'])==236 and not any(v['native_accepted'] for v in record['source_rejection_outcomes'])
  assert r['raw'][label]=={key:record[key] for key in ['groups','difference_groups','difference_counts']}
 keys=lambda label:{(d['index'],d['field']) for d in raw['records'][label]['differences']}
 common={i for i in range(1528) if i not in {v['index'] for v in baseline['rejections']} and i not in {v['index'] for v in raw['source_rejections']}}
 new={v for v in keys('current') if v[0] in common};before=keys('baseline')
 expected=dict(resolved=sorted(before-new),introduced=sorted(new-before),retained=sorted(new&before),newly_accepted=[v['index'] for v in baseline['rejections']])
 assert raw['changes']=={k:[list(v) if isinstance(v,tuple) else v for v in values] for k,values in expected.items()} and r['changes']==raw['changes']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ridge-cv-leverage-') and not work.exists() and r['cleanup']['removed']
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
 larger=json.loads((OUT/'larger.json').read_text());assert larger['configurations']==384 and larger['accepted']==384 and len(larger['source_rejections'])==0 and not larger['sign_or_basis_substitution']
 assert all(sha(path)==h for path,h in larger['inputs'].items()) and larger['binaries']==raw['binaries']
 for label,record in larger['records'].items():
  assert record['groups']==3456 and not record['rejections']
  assert len(record['source_rejection_outcomes'])==0 and not any(v['native_accepted'] for v in record['source_rejection_outcomes'])
  assert record['difference_groups']==len(record['differences'])==sum(record['difference_counts'].values())
  assert record['difference_counts']==dict(collections.Counter(d['field'] for d in record['differences']))
  assert r['larger'][label]=={key:record[key] for key in ['groups','difference_groups','difference_counts']}
 lkeys=lambda label:{(d['index'],d['field']) for d in larger['records'][label]['differences']}
 lnew=lkeys('current');lold=lkeys('baseline')
 lchange=dict(resolved=sorted(lold-lnew),introduced=sorted(lnew-lold),retained=sorted(lnew&lold),newly_accepted=[])
 assert larger['changes']=={k:[list(v) for v in values] for k,values in lchange.items()} and r['larger_changes']==larger['changes']
 flag=r['baseline_ieee'];assert flag['passed'] and flag['returncode']==0 and flag['source_sha256']==p['inputs'][str(ROOT/'test/test_ridge_eigen_ieee.f90')]
 assert all(len(flag[key])==64 for key in ['source_sha256','executable_sha256','kernel_sha256']) and 'test_ridge_eigen_ieee' in bins
 diagnostic=(OUT/'baseline_ieee.log').read_text();assert flag['diagnostic'] in diagnostic and 'SIGFPE' not in diagnostic
 direct=json.loads((OUT/'direct.json').read_text());assert direct['configurations']==direct['groups']==6592 and direct['no_substitutions'] and direct['numpy']=='2.2.6' and direct['openblas_core']=='SkylakeX' and 'OpenBLAS 0.3.29' in direct['openblas_config']
 assert direct['difference_groups']==len(direct['differences'])==sum(direct['difference_counts'].values()) and direct['exact_groups']+direct['difference_groups']==direct['groups']
 assert direct['library_sha256']==bins['numpy_matvec'] and all(sha(path)==h for path,h in direct['inputs'].items())
 assert r['direct']=={key:direct[key] for key in ['configurations','groups','exact_groups','difference_groups','difference_counts','input_sha256','reference_output_sha256','native_output_sha256']}
 diagonal=json.loads((OUT/'diagonal.json').read_text());assert diagonal['configurations']==1552 and diagonal['no_substitutions'] and diagonal['numpy']=='2.2.6' and diagonal['sklearn']=='1.6.1'
 assert all(sha(path)==h for path,h in diagonal['inputs'].items())
 assert set(diagonal['records'])==set(diagonal['binaries'])=={'checked','optimized'}
 for profile,record in diagonal['records'].items():
  assert record['groups']==1552 and record['exact_groups']+record['difference_groups']==1552
  assert record['difference_groups']==len(record['differences'])==sum(record['difference_counts'].values())
  assert diagonal['binaries'][profile]==bins['ridge_eigen_diagonal_'+profile]
  assert r['diagonal'][profile]=={key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']}
 provenance=json.loads((ROOT/'validation/numpy_matvec_reference.json').read_text());assert provenance['upstream']=='NumPy 2.2.6' and provenance['sha256']=='b9e32462837e4e40ae6eb3bb24d99bb8e253911743f0a5a27d04d2a60cbf67ca' and sha(ROOT/provenance['local'])==provenance['sha256']
 covariance=json.loads((OUT/'covariance.json').read_text());assert covariance['configurations']==4154 and covariance['no_substitutions'] and covariance['openblas_core']=='SkylakeX'
 assert all(sha(path)==h for path,h in covariance['inputs'].items())
 for profile,record in covariance['records'].items():
  assert record['groups']==record['exact_groups']==4154 and record['difference_groups']==0 and not record['differences']
  assert covariance['binaries'][profile]==bins['ridge_covariance_product_'+profile] and record['native_output_sha256']==covariance['reference_output_sha256']
  assert r['covariance'][profile]=={key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']}
 pre=json.loads((ROOT/'validation/results/ridge_cv_covariance_product/preflight.json').read_text());pr=json.loads((ROOT/'validation/results/ridge_cv_covariance_product/preflight_raw.json').read_text())
 assert all(sha(path)==h for path,h in pre['inputs'].items()) and pre['raw_sha256']==sha(ROOT/'validation/results/ridge_cv_covariance_product/preflight_raw.json')
 assert all(pr[key]==covariance[key] for key in ['input_sha256','reference_output_sha256'])
 assert all(pr['records'][key]['difference_groups']==0 and pr['records'][key]['native_output_sha256']==covariance['reference_output_sha256'] for key in ['checked','optimized'])
 prework=Path(pre['cleanup']['workspace']).resolve();assert prework.parent==Path(tempfile.gettempdir()).resolve() and prework.name.startswith('fsklearn-covariance-preflight-') and pre['cleanup']['removed'] and not prework.exists()
 references=json.loads((ROOT/'validation/ridge_covariance_reference.json').read_text());assert len(references['files'])==7 and references['version']=='0.3.29' and references['target']=='SkylakeX'
 assert all(sha(ROOT/v['local'])==v['sha256'] for v in references['files'])
 leverage=json.loads((OUT/'leverage.json').read_text());assert leverage['configurations']==7946 and leverage['sparse_configurations']==176 and leverage['no_substitutions'] and leverage['openblas_core']=='SkylakeX'
 assert all(sha(path)==h for path,h in leverage['inputs'].items())
 for profile,record in leverage['records'].items():
  assert record['groups']==record['exact_groups']==16068 and record['difference_groups']==0 and not record['differences']
  assert leverage['binaries'][profile]==bins['ridge_leverage_'+profile] and record['native_output_sha256']==leverage['reference_output_sha256']
  assert r['leverage'][profile]=={key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']}
 pre=json.loads((OUT/'preflight.json').read_text());pr=json.loads((OUT/'preflight_raw.json').read_text())
 assert all(sha(path)==h for path,h in pre['inputs'].items()) and pre['raw_sha256']==sha(OUT/'preflight_raw.json')
 assert all(pr[key]==leverage[key] for key in ['input_sha256','reference_output_sha256'])
 assert all(pr['records'][key]['difference_groups']==0 and pr['records'][key]['native_output_sha256']==leverage['reference_output_sha256'] for key in ['checked','optimized'])
 prework=Path(pre['cleanup']['workspace']).resolve();assert prework.parent==Path(tempfile.gettempdir()).resolve() and prework.name.startswith('fsklearn-leverage-preflight-') and pre['cleanup']['removed'] and not prework.exists()
 references=json.loads((ROOT/'validation/ridge_leverage_reference.json').read_text());assert len(references['files'])==8 and references['version']=='0.3.29' and references['target']=='SkylakeX'
 assert all(sha(ROOT/v['local'])==v['sha256'] for v in references['files'])
 import compare_ridge_cv_evr as oracle
 import compare_ridge_cv_preprocess as larger_fixtures
 selections={}
 for name,grid,fixture_list in [('original',raw,list(oracle.fixtures())),('larger',larger,list(larger_fixtures.fixtures()))]:
  probe=json.loads((OUT/(name+'_selection.json')).read_text());assert probe['binaries']==grid['binaries'] and probe['fixtures']==name and all(sha(path)==h for path,h in probe['source_inputs'].items())
  alpha_cases={index for index,field in grid['changes']['introduced'] if field=='alpha'}
  assert {v['index'] for v in probe['cases']}==alpha_cases
  for case in probe['cases']:
   fixture=fixture_list[case['index']];assert fixture==case['case'];data=oracle.matrices(fixture)
   assert hashlib.sha256(oracle.request(fixture,data).encode()).hexdigest()==case['input_sha256']
   source=oracle.source(fixture,data);saved=case['outputs']['source']
   assert oracle.np.array_equal(source['scores'].ravel(),saved['scores'],equal_nan=True) and float(source['alpha'][0,0])==saved['alpha']
   assert case['outputs']['baseline']['alpha']==saved['alpha'] and case['outputs']['current']['alpha']!=saved['alpha']
  selections[name]=len(probe['cases'])
 assert direct['difference_groups']==0 and direct['reference_output_sha256']==direct['native_output_sha256']
 assert all(v['difference_groups']==0 and v['native_output_sha256']==diagonal['reference_output_sha256'] for v in diagonal['records'].values())
 m=json.loads((OUT/'memory.json').read_text());assert m['passed'] and 0<m['peak_working_set_bytes']<128*1024**2 and m['avoided_dense_design_bytes']==204800000 and m['executable_sha256']==bins['ridge_cv_evr_memory_probe']
 assert r['status']==('validated_with_recorded_raw_differences' if any(v['difference_groups'] for v in leverage['records'].values()) or any(v['difference_groups'] for v in covariance['records'].values()) or any(v['difference_groups'] for v in diagonal['records'].values()) or direct['difference_groups'] or current['difference_groups'] or larger['records']['current']['difference_groups'] or any(v['current_differences'] for v in r['retained'].values()) else 'passed')
 result=dict(status='passed',inputs=len(inputs),evidence=len(r['evidence']),native_suites=22,configurations=1528,raw_current_differences=current['difference_groups'],raw_baseline_differences=baseline['difference_groups'],changes={key:len(value) for key,value in raw['changes'].items()},retained=r['retained'],larger_differences={k:v['difference_groups'] for k,v in larger['records'].items()},larger_changes={k:len(v) for k,v in larger['changes'].items()},baseline_ieee_passed=flag['passed'],direct_differences=direct['difference_groups'],diagonal_differences={key:value['difference_groups'] for key,value in diagonal['records'].items()},introduced_selection_cases=selections,covariance_differences={key:value['difference_groups'] for key,value in covariance['records'].items()},leverage_differences={key:value['difference_groups'] for key,value in leverage['records'].items()},case_artifacts=len(artifacts),cleanup_confirmed=True)
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print('RidgeCV leverage audit PASS:',json.dumps(result))

if __name__=='__main__':main()
