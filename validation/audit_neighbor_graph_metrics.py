"""Independently recompute Source graph fixtures and verify complete evidence."""
from pathlib import Path
import hashlib,json,tempfile,warnings
import numpy as np
import compare_neighbor_graph_metrics as ref
import build_neighbor_graph_metrics as cfg
OUT=cfg.OUT;sha=cfg.sha

def main():
 p=json.loads((OUT/'package_report.json').read_bytes());r=json.loads((OUT/'report.json').read_bytes())
 assert p['status']==r['status']=='passed' and p['tests']==cfg.TESTS
 frozen=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in frozen.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 for name,v in r.get('reused_reports',{}).items():
  raw=json.loads((OUT/name).read_bytes())
  assert sha(OUT/name)==v['sha256'] and raw['executable_sha256']==v['executable_sha256'] and len(raw['inputs'])==v['verified_inputs']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-neighbor-graph-metrics-') and r['cleanup']['removed'] and not work.exists()
 assert r['optimized_scope']==['src/sklearn_neighbor_sparse_query.f90','src/sklearn_neighbor_query.f90','src/sklearn_neighbor_graph.f90']
 requests=hashlib.sha256();reference=hashlib.sha256();good=[];bad=[];limits=[];groups=0
 cases=list(ref.fixtures())
 for index,c in enumerate(cases):
  x,q=ref.case_data(c);requests.update(ref.request(c,x,q).encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=ref.source(c,x,q)
   except ref.objects.UnsafeSourceGraph as e:limits.append(dict(index=index,case=c,reason=e.details.get('reason','invalid Source CSR indices'),pairs=e.details.get('undefined_pairs',[])));continue
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as e:bad.append(dict(index=index,case=c,error=ref.objects.error_text(e)));continue
  good.append(index);groups+=len(want)
  for values in want:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 for profile,record in r['profiles'].items():
  assert record['native_suites']==cfg.TESTS
  if profile=='checked':assert {Path(path).stem:v for path,v in p['binaries'].items()}==record['binaries']
  raw=json.loads((OUT/(profile+'_metrics.json')).read_bytes())
  assert raw['scope']=='full' and raw['status'] in ['passed','passed_with_limits'] and raw['no_substitutions'] and not raw['failures'] and not raw['batch_failures']
  assert all(sha(path)==h for path,h in raw['inputs'].items())
  assert raw['executable_sha256']==record['binaries']['reference_neighbor_graph_metrics']['sha256']
  assert record['metrics']=={k:raw[k] for k in record['metrics']}
  assert raw['configurations']==len(cases) and raw['defined_accepted_indices']==good and json.dumps(raw['rejected_cases'],sort_keys=True)==json.dumps(bad,sort_keys=True)
  assert raw['accepted_indices']==sorted(good+[v['index'] for v in limits]) and raw['groups']==groups
  assert raw['input_sha256']==requests.hexdigest() and raw['reference_output_sha256']==reference.hexdigest()
  assert raw['matching_rejections']==raw['source_rejections']==len(bad)
  assert {v['index'] for v in raw['native_rejections']}=={v['index'] for v in bad} and all(v['returncode'] for v in raw['native_rejections'])
  assert raw['unsafe_source_accepted']==len(limits) and len(raw['unsafe_source_graphs'])==len(limits)
  for actual,expected in zip(raw['unsafe_source_graphs'],limits):
   assert actual['index']==expected['index'] and json.dumps(actual['case'],sort_keys=True)==json.dumps(expected['case'],sort_keys=True)
   assert actual['source'].get('reason','invalid Source CSR indices')==expected['reason'] and actual['source'].get('undefined_pairs',[])==expected['pairs']
   assert actual['safe_native_execution'] and not actual['numerical_parity_claimed']
  assert set(record['guards'])=={'weighted_kd','missing_variance','mutated_precomputed'}
  for guard,v in record['guards'].items():
   text=(OUT/(profile+'_guard_'+guard+'.log')).read_text();assert text==v['output'] and v['returncode'] and v['diagnostic'] in text and 'fscikit-learn:' in text
   assert not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  old=json.loads((OUT/(profile+'_retained.json')).read_bytes());assert old['verification_complete'] and old['profile']==('release' if profile=='optimized' else 'checked') and all(v['passed'] for v in old['checks'])
  assert old['executable_sha256']==record['binaries']['reference_neighbor_graph_driver']['sha256'] and old['fixtures']==record['retained_fixtures']
  invalid=json.loads((OUT/(profile+'_invalid.json')).read_bytes());assert invalid['verification_complete'] and invalid['profile']==('release' if profile=='optimized' else 'checked') and all(v['passed'] for v in invalid['checks'])
  assert invalid['executable_sha256']==record['binaries']['reference_neighbor_graph_driver']['sha256']
  assert 0<record['memory']['peak_working_set_bytes']<record['memory']['limit_bytes']==128*1024**2
 a,b=[r['profiles'][v]['metrics'] for v in ['checked','optimized']]
 result=dict(status='passed_with_limits' if limits else 'passed',inputs=len(frozen),evidence=len(r['evidence']),native_suites_per_profile=len(cfg.TESTS),configurations=len(cases),defined_accepted=len(good),source_limits=len(limits),groups=groups,matching_rejections=len(bad),native_profile_hashes_equal=a['native_output_sha256']==b['native_output_sha256'],cleanup=r['cleanup'])
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
