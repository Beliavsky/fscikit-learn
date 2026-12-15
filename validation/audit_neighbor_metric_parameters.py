"""Recompute raw sklearn object-metric fixtures and audit retained evidence."""
from pathlib import Path
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",LOKY_MAX_CPU_COUNT="1")
import hashlib,json,tempfile,warnings
import numpy as np
import build_neighbor_metric_parameters as cfg
import compare_neighbor_object_queries as queries
import compare_neighbor_object_outputs as outputs
import neighbor_object_reference as objects
import compare_neighbor_parameter_queries as named_queries
import compare_neighbor_parameter_outputs as named_outputs
import neighbor_parameter_reference as parameters
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 p=json.loads((OUT/'package_report.json').read_text());r=json.loads((OUT/'report.json').read_text())
 assert p['status']==r['status']=='passed' and p['tests']==cfg.TESTS and len(p['tests'])==26
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 for path,details in r.get('reused_reports',{}).items():
  cached=json.loads((OUT/path).read_text())
  assert sha(OUT/path)==details['sha256'] and len(cached['inputs'])==details['verified_inputs']
  assert cached['executable_sha256']==details['executable_sha256']
 assert r['optimized_scope']==['src/'+v+'.f90' for v in ['sklearn_neighbor_metric_params','sklearn_pairwise_distances','sklearn_neighbor_selection','sklearn_neighbor_query','sklearn_neighbors']]
 work=Path(r['cleanup']['workspace']).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-neighbor-metric-parameters-') and r['cleanup']['removed'] and not work.exists()
 qcases=list(queries.fixtures());qrequest=hashlib.sha256();qreference=hashlib.sha256();accepted=[];rejected=[];undefined_cases=[];groups=0
 for index,c in enumerate(qcases):
  x,q=queries.case_data(c);qrequest.update(queries.request(c,x,q).encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=queries.source(c,x,q)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:
    rejected.append(dict(index=index,case=c,error=objects.error_text(error)));continue
  accepted.append(index);groups+=len(want)
  undefined=queries.undefined_source_pairs(c,x,q)
  if undefined:undefined_cases.append(dict(index=index,case=c,pairs=undefined))
  else:
   for values in want:qreference.update(np.asarray(values,dtype=np.float64).tobytes())
 assert {c['metric'] for c in qcases}==set(objects.METRICS) and {c['model'] for c in qcases}==set(range(5))
 assert {c['algorithm'] for c in qcases}=={'auto','brute','kd_tree','ball_tree'}
 for field in ['storage','query_storage','implicit','mutate']:assert {c[field] for c in qcases}=={0,1}
 request=hashlib.sha256();reference=hashlib.sha256();good=[];bad=[];score_bad=[]
 for index,c in enumerate(outputs.fixtures()):
  data=outputs.matrices(c)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=outputs.source(c,data)
   except (ValueError,TypeError,IndexError,NotImplementedError):
    request.update(outputs.request(c,data,False).encode());bad.append(index);continue
  good.append(index);request.update(outputs.request(c,data,want['score_error'] is None).encode())
  if want['score_error']:score_bad.append(index)
  for values in want['values']:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 named_cases=list(named_queries.fixtures());named_requests=hashlib.sha256();named_reference=hashlib.sha256();named_good=[];named_bad=[];named_unsafe=[];named_groups=0
 for index,c in enumerate(named_cases):
  x,q=named_queries.case_data(c);named_requests.update(named_queries.request(c,x,q).encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=named_queries.source(c,x,q)
   except parameters.UnsafeSourceGraph as error:
    named_unsafe.append(dict(index=index,case=c,source=error.details));continue
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as error:
    named_bad.append(dict(index=index,case=c,error=parameters.error_text(error)));continue
  named_good.append(index);named_groups+=len(want)
  for values in want:named_reference.update(np.asarray(values,dtype=np.float64).tobytes())
 assert {c['metric'] for c in named_cases}==set(parameters.CASES) and {c['model'] for c in named_cases}==set(range(5))
 for field in ['storage','query_storage','implicit','mutate']:assert {c[field] for c in named_cases}=={0,1}
 parameter_requests=hashlib.sha256();parameter_reference=hashlib.sha256();parameter_good=[];parameter_bad=[];parameter_score_bad=[]
 for index,c in enumerate(named_outputs.fixtures()):
  data=named_outputs.matrices(c)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=named_outputs.source(c,data)
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError):
    parameter_requests.update(named_outputs.request(c,data,False).encode());parameter_bad.append(index);continue
  parameter_good.append(index);parameter_requests.update(named_outputs.request(c,data,want['score_error'] is None).encode())
  if want['score_error']:parameter_score_bad.append(index)
  for values in want['values']:parameter_reference.update(np.asarray(values,dtype=np.float64).tobytes())
 for profile,record in r['profiles'].items():
  for label,driver in [('parameter_queries','reference_neighbor_parameter_queries'),('parameter_outputs','reference_neighbor_parameter_outputs')]:
   report=json.loads((OUT/(profile+'_'+label+'.json')).read_text())
   assert report['status'] in ['passed','passed_with_limits'] and not report['failures'] and report['no_substitutions']
   assert all(sha(path)==h for path,h in report['inputs'].items())
   assert report['executable_sha256']==record['binaries'][driver]['sha256']
   assert record['named_reports'][label]=={key:report[key] for key in record['named_reports'][label]}
   if label=='parameter_queries':
    assert report['configurations']==len(named_cases) and report['accepted_indices']==sorted(named_good+[v['index'] for v in named_unsafe]) and report['rejected_cases']==named_bad
    assert report['defined_accepted_indices']==named_good and report['defined_accepted']==len(named_good)
    assert report['accepted']==len(named_good)+len(named_unsafe) and report['groups']==named_groups and report['matching_rejections']==report['source_rejections']==len(named_bad)
    assert report['unsafe_source_accepted']==len(named_unsafe) and len(report['unsafe_source_graphs'])==len(named_unsafe)
    for actual,expected in zip(report['unsafe_source_graphs'],named_unsafe):
     # JSON round-tripping normalizes NaNs for a stable structural comparison.
     assert json.dumps({k:actual[k] for k in expected},sort_keys=True)==json.dumps(expected,sort_keys=True)
     assert actual['safe_native_execution'] and not actual['numerical_parity_claimed']
     assert actual['request']==named_queries.request(expected['case'],*named_queries.case_data(expected['case']))
     assert not any(v in actual['stdout']+actual['stderr'] for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
     assert actual['returncode']==0 or 'fscikit-learn:' in actual['stdout']+actual['stderr']
    assert not report['batch_failures']
    assert report['input_sha256']==named_requests.hexdigest() and report['reference_output_sha256']==named_reference.hexdigest()
    assert {v['index'] for v in report['native_rejections']}=={v['index'] for v in named_bad} and all(v['returncode'] for v in report['native_rejections'])
   else:
    assert report['configurations']==len(parameter_good)+len(parameter_bad) and report['accepted']==len(parameter_good) and report['groups']==7*len(parameter_good)
    assert [v['index'] for v in report['source_rejections']]==report['matching_rejections']==parameter_bad
    assert [v['index'] for v in report['source_score_rejections']]==report['matching_score_rejections']==parameter_score_bad
    assert report['input_sha256']==parameter_requests.hexdigest() and report['reference_output_sha256']==parameter_reference.hexdigest()
  assert set(record['named_guards'])=={'weighted_kd','missing_variance','mahalanobis_csr'}
  for guard,details in record['named_guards'].items():
   text=(OUT/(profile+'_parameter_guard_'+guard+'.log')).read_text()
   assert text==details['output'] and details['returncode'] and details['diagnostic'] in text and 'fscikit-learn:' in text
   assert not any(v in text for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   if guard=='missing_variance':assert 'Named parameter fit accepted before deferred query' in text

  assert record['native_suites']==p['tests']
  if profile=='checked':assert {Path(path).stem:v for path,v in p['binaries'].items()}==record['binaries']
  for label,driver in [('object_queries','reference_neighbor_object_queries'),('object_outputs','reference_neighbor_object_outputs')]:
   report=json.loads((OUT/(profile+'_'+label+'.json')).read_text())
   assert report['status'] in ['passed','passed_with_limits'] and not report['failures'] and report['no_substitutions']
   assert all(sha(path)==h for path,h in report['inputs'].items())
   assert report['executable_sha256']==record['binaries'][driver]['sha256']
   assert record['object_reports'][label]=={key:report[key] for key in record['object_reports'][label]}
   if label=='object_queries':
    assert [{k:v for k,v in row.items() if k!='raw_source'} for row in report['undefined_source_cases']]==undefined_cases
    assert report['reference_hash_scope']=='defined-source cases' and not report['strict_parity']
    assert all(v['index'] in {row['index'] for row in undefined_cases} for v in report['undefined_source_differences'])
    assert report['configurations']==len(qcases) and report['accepted_indices']==accepted and report['rejected_cases']==rejected
    assert report['accepted']==len(accepted) and report['groups']==groups and report['matching_rejections']==report['source_rejections']==len(rejected)
    assert report['input_sha256']==qrequest.hexdigest() and report['reference_output_sha256']==qreference.hexdigest()
    assert {v['index'] for v in report['native_rejections']}=={v['index'] for v in rejected} and all(v['returncode'] for v in report['native_rejections'])
   else:
    assert report['configurations']==len(good)+len(bad) and report['accepted']==len(good) and report['groups']==6*len(good)
    assert [v['index'] for v in report['source_rejections']]==report['matching_rejections']==bad
    assert [v['index'] for v in report['source_score_rejections']]==report['matching_score_rejections']==score_bad
    assert report['input_sha256']==request.hexdigest() and report['reference_output_sha256']==reference.hexdigest()
  for guard,details in record['object_guards'].items():
   text=(OUT/(profile+'_object_guard_'+guard+'.log')).read_text()
   assert text==details['output'] and details['returncode'] and details['diagnostic'] in text and 'fscikit-learn:' in text
   assert not any(v in text for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  for label,expected in [('queries',(2976,1384,5248)),('metrics',(2304,1792,10752)),('extended_queries',(2480,1980,7524)),('extended_metrics',(3840,3840,23040))]:
   report=json.loads((OUT/(profile+'_'+label+'.json')).read_text())
   assert report['status'] in ['passed','passed_with_limits'] and not report['failures'] and report['no_substitutions']
   assert (report['configurations'],report['accepted'],report['groups'])==expected
   assert all(sha(path)==h for path,h in report['inputs'].items())
  for name in ['regression','classification']:
   report=json.loads((OUT/(profile+'_'+name+'.json')).read_text())
   assert report['strict_parity'] and not report['differences'] and report['failed_comparison_groups']==0
   assert report['source_sha256']==inputs[str(ROOT/'src/sklearn_neighbors.f90')]
   assert record['retained'][name]=={key:report[key] for key in record['retained'][name]}
  sparse=json.loads((OUT/(profile+'_sparse/sparse_neighbors.json')).read_text())
  assert sparse['verification_complete'] and all(v['passed'] for v in sparse['checks'])
  memory=record['memory'];assert 0<memory['peak_working_set_bytes']<memory['limit_bytes']==128*1024**2
 a,b=[r['profiles'][v] for v in ['checked','optimized']]
 for label in ['parameter_queries','parameter_outputs']:
  assert all(a['named_reports'][label][key]==b['named_reports'][label][key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256'])
 for label in ['object_queries','object_outputs']:
  assert all(a['object_reports'][label][key]==b['object_reports'][label][key] for key in ['configurations','accepted','groups','input_sha256','reference_output_sha256'])
 result=dict(status='passed_with_limits',undefined_source_query_cases=len(undefined_cases),inputs=len(inputs),evidence=len(r['evidence']),native_suites_per_profile=26,named_query_configurations=len(named_cases),named_query_accepted=len(named_good)+len(named_unsafe),named_query_defined_accepted=len(named_good),named_query_unsafe_source_accepted=len(named_unsafe),named_query_groups=named_groups,named_prediction_configurations=len(parameter_good)+len(parameter_bad),named_prediction_groups=7*len(parameter_good),query_configurations=len(qcases),accepted=len(accepted),matching_rejections=len(rejected),query_groups_per_profile=groups,prediction_configurations=len(good)+len(bad),prediction_groups_per_profile=6*len(good),score_rejections=len(score_bad),cleanup=r['cleanup'])
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
