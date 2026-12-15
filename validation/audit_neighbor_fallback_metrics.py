"""Recompute Source query coverage, hashes, native evidence and owned cleanup."""
from pathlib import Path
import hashlib,json,tempfile,warnings
import compare_supervised_neighbor_queries as oracle
import numpy as np
import build_neighbor_fallback_metrics as cfg
import compare_neighbor_fallback_metric_queries as fixtures
import compare_neighbor_fallback_metrics as metric_oracle
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 p=json.loads((OUT/'package_report.json').read_text());r=json.loads((OUT/'report.json').read_text())
 assert p['status']==r['status']=='passed' and p['tests']==cfg.TESTS and len(p['tests'])==20
 inputs=dict(p['inputs'],**r['inputs']);assert all(sha(path)==h for path,h in inputs.items())
 assert all(sha(OUT/path)==h for path,h in r['evidence'].items())
 assert r['optimized_scope']==['src/sklearn_neighbor_query.f90','src/sklearn_neighbors.f90']
 work=Path(r['cleanup']['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-neighbor-fallback-metrics-') and r['cleanup']['removed'] and not work.exists()
 cases=list(fixtures.fixtures());requests=hashlib.sha256();reference=hashlib.sha256();accepted=[];rejections=[];groups=0
 for index,c in enumerate(cases):
  x,q=fixtures.case_data(c);requests.update(oracle.request(c,x,q).encode())
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=oracle.source(c,x,q)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:rejections.append(dict(index=index,case=c,error=type(error).__name__+': '+str(error)));continue
  accepted.append(index);groups+=len(want)
  for values in want:reference.update(np.asarray(values,dtype=np.float64).tobytes())
 keys=lambda c:(c['model'],c['family'])
 assert set(keys(c) for c in cases)=={(model,family) for model in range(4) for family in ([0,1,2] if model<2 else [3,4])}
 for parameter,expected in [('storage',{0,1}),('query_storage',{0,1}),('implicit',{0,1}),('mutate',{0,1}),('outputs',{1,2}),('sort',{0,1})]:
  assert {c[parameter] for c in cases}==expected
 for profile,record in r['profiles'].items():
  assert record['native_suites']==p['tests']
  report=json.loads((OUT/(profile+'_queries.json')).read_text())
  assert report['status']=='passed' and not report['failures'] and report['no_substitutions'] and report['sklearn']=='1.6.1'
  assert report['configurations']==len(cases) and report['accepted_indices']==accepted and report['rejected_cases']==rejections
  assert report['accepted']==len(accepted) and report['source_rejections']==report['matching_rejections']==len(rejections) and report['groups']==groups
  assert {v['index'] for v in report['native_rejections']}=={v['index'] for v in rejections} and all(v['returncode'] for v in report['native_rejections'])
  assert report['input_sha256']==requests.hexdigest() and report['reference_output_sha256']==reference.hexdigest()
  assert all(sha(path)==h for path,h in report['inputs'].items())
  assert record['queries']=={key:report[key] for key in record['queries']}
  assert report['executable_sha256']==record['binaries']['reference_supervised_neighbor_queries']['sha256']
  if profile=='checked':
   assert {Path(path).stem:v for path,v in p['binaries'].items()}==record['binaries']
  for guard,diagnostic in [('unfitted_k','nearest_neighbors is not fitted'),('unfitted_radius','radius neighbors is not fitted')]:
   text=(OUT/(profile+'_guard_'+guard+'.log')).read_text();assert diagnostic in text and not any(v in text for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  for name in ['queries','metrics']:
   extended=json.loads((OUT/(profile+'_extended_'+name+'.json')).read_text())
   assert extended['status']=='passed' and not extended['failures'] and extended['no_substitutions']
   if name=='queries':
    assert (extended['configurations'],extended['accepted'],extended['groups'],extended['matching_rejections'],extended['source_rejections'])==(2480,1980,7524,500,500)
   else:
    assert (extended['configurations'],extended['accepted'],extended['groups'])==(3840,3840,23040)
    assert len(extended['source_score_rejections'])==len(extended['matching_score_rejections'])==308
   assert record['extended'][name]=={key:extended[key] for key in record['extended'][name]}
   assert all(sha(path)==h for path,h in extended['inputs'].items())
   driver='reference_supervised_neighbor_queries' if name=='queries' else 'reference_supervised_neighbor_metrics'
   assert extended['executable_sha256']==record['binaries'][driver]['sha256']
  for name in ['regression','classification']:
   retained=json.loads((OUT/(profile+'_'+name+'.json')).read_text());assert retained['strict_parity'] and not retained['differences'] and retained['failed_comparison_groups']==0
   assert retained['source_sha256']==inputs[str(ROOT/'src/sklearn_neighbors.f90')]
   assert record['retained'][name]=={key:retained[key] for key in record['retained'][name]}
  sparse=json.loads((OUT/(profile+'_sparse/sparse_neighbors.json')).read_text());assert sparse['verification_complete'] and all(v['passed'] for v in sparse['checks'])
  assert record['sparse']==dict(fixtures=sparse['fixtures'],groups=len(sparse['checks']),source_rejections=len(sparse['source_rejections']))
  memory=record['memory'];assert 0<memory['peak_working_set_bytes']<memory['limit_bytes']==128*1024**2 and memory['avoided_dense_training_bytes']==48000000000
 metric_requests=hashlib.sha256();metric_reference=hashlib.sha256();metric_good=[];metric_bad=[];metric_score_bad=[]
 for index,c in enumerate(metric_oracle.fixtures()):
  data=metric_oracle.matrices(c)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=metric_oracle.source(c,data)
   except (ValueError,TypeError,IndexError,NotImplementedError) as error:
    metric_requests.update(metric_oracle.request(c,data,False).encode());metric_bad.append(index);continue
  metric_good.append(index);metric_requests.update(metric_oracle.request(c,data,want['score_error'] is None).encode())
  if want['score_error']:metric_score_bad.append(index)
  for values in want['values']:metric_reference.update(np.asarray(values,dtype=np.float64).tobytes())
 for profile,record in r['profiles'].items():
  metric=json.loads((OUT/(profile+'_metrics.json')).read_text())
  assert metric['status']=='passed' and not metric['failures'] and metric['no_substitutions']
  assert metric['accepted']==len(metric_good) and metric['groups']==6*len(metric_good) and metric['configurations']==len(metric_good)+len(metric_bad)
  assert [v['index'] for v in metric['source_rejections']]==metric['matching_rejections']==metric_bad
  assert [v['index'] for v in metric['source_score_rejections']]==metric['matching_score_rejections']==metric_score_bad
  assert metric['input_sha256']==metric_requests.hexdigest() and metric['reference_output_sha256']==metric_reference.hexdigest()
  assert all(sha(path)==h for path,h in metric['inputs'].items())
  assert record['metrics']=={key:metric[key] for key in record['metrics']} and metric['executable_sha256']==record['binaries']['reference_supervised_neighbor_metrics']['sha256']
  for guard,diagnostic in [('infinity','X contains infinity'),('nan_nonmissing','X contains NaN or infinity'),('sparse','unsupported sparse neighbor metric'),('mutable_reject','X contains NaN or infinity'),('bad_tree','metric is not supported by BallTree')]:
   text=(OUT/(profile+'_metric_guard_'+guard+'.log')).read_text();assert diagnostic in text and not any(v in text for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
 baseline_names=['prediction_before_weighted_mode.json','weighted_mode_negative_control.json','package_before_weighted_mode.json']
 present=[(OUT/name).is_file() for name in baseline_names]
 assert not any(present) or all(present),'incomplete development baseline evidence'
 baseline_verified=all(present)
 if baseline_verified:
  before=json.loads((OUT/'prediction_before_weighted_mode.json').read_text())
  control=json.loads((OUT/'weighted_mode_negative_control.json').read_text())
  assert before['status']=='failed' and len(before['failures'])==65
  assert control['status']=='expected_failure' and control['returncode']
  assert 'weighted_mode keeps initial class when its count is NaN' in control['output']
  assert not any(v in control['output'] for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  assert control['test_source_sha256']==inputs[str(ROOT/'test/test_neighbor_fallback_metrics.f90')]
  assert control['baseline_package_sha256']==sha(OUT/'package_before_weighted_mode.json')
  for profile in r['profiles']:
   after=json.loads((OUT/(profile+'_metrics.json')).read_text())
   assert (after['configurations'],after['accepted'],after['input_sha256'],after['reference_output_sha256'])==(before['configurations'],before['accepted'],before['input_sha256'],before['reference_output_sha256'])
 a,b=[r['profiles'][v] for v in ['checked','optimized']]
 assert a['queries']['input_sha256']==b['queries']['input_sha256'] and a['retained']==b['retained'] and a['sparse']==b['sparse']
 result=dict(status='passed',development_baseline_verified=baseline_verified,inputs=len(inputs),evidence=len(r['evidence']),native_suites_per_profile=20,query_configurations=len(cases),accepted=len(accepted),matching_rejections=len(rejections),query_groups_per_profile=groups,metric_prediction_configurations=len(metric_good)+len(metric_bad),metric_prediction_groups_per_profile=6*len(metric_good),metric_score_rejections=len(metric_score_bad),profiles=r['profiles'],cleanup=r['cleanup'])
 (OUT/'audit_report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Fallback neighbor metric audit PASS:',json.dumps({key:value for key,value in result.items() if key!='profiles'}))

if __name__=='__main__':main()
