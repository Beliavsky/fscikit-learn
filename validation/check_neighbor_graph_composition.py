"""Checked fpm consumer, raw Source comparisons, memory and owned cleanup."""
from pathlib import Path
import argparse,json,os,shutil,stat,subprocess,sys,tempfile
import build_neighbor_graph_composition as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def reusable(record,exe,scope):
 try:
  return (record['status'] in ['passed','passed_with_limits'] and record['scope']==scope
   and not record['failures'] and not record['batch_failures']
   and record['executable_sha256']==sha(exe)
   and all(sha(path)==value for path,value in record['inputs'].items()))
 except (OSError,ValueError,KeyError,TypeError):return False


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reuse-existing',action='store_true');args=ap.parse_args()
 if not args.reuse_existing:cfg.build()
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(path)==value for path,value in package['inputs'].items())
 binaries={Path(path).stem:Path(path) for path in package['binaries']}
 assert all(sha(path)==package['binaries'][str(path)]['sha256'] for path in binaries.values())
 scripts=['check_neighbor_graph_composition','build_neighbor_graph_composition',
  'compare_neighbor_graph_composition','neighbor_graph_composition_reference',
  'compare_neighbor_graph_metrics','neighbor_parameter_reference','neighbor_object_reference',
  'compare_neighbor_object_queries','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(name+'.py')):sha(ROOT/'validation'/(name+'.py')) for name in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],
  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 reused={};records={}
 for name,script,exe,scope in [('checked_full','compare_neighbor_graph_composition','reference_neighbor_graph_composition','full'),
  ('checked_metrics_smoke','compare_neighbor_graph_metrics','reference_neighbor_graph_metrics','smoke')]:
  target=OUT/(name+'.json')
  try:record=json.loads(target.read_bytes())
  except (OSError,ValueError):record={}
  if args.reuse_existing and reusable(record,binaries[exe],scope):reused[name]=sha(target)
  else:
   command=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',binaries[exe],'--report',target]
   if scope=='smoke':command.append('--smoke')
   with (OUT/(name+'.log')).open('w') as log:
    process=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3000:])
   record=json.loads(target.read_bytes())
  assert reusable(record,binaries[exe],scope),name
  records[name]=record;print(name,record['status'],flush=True)
 raw=records['checked_full'];accepted=set(raw['accepted_indices']);rejected=set(raw['matching_rejections'])
 limits={v['index'] for v in raw['source_limits']};ownership=raw['ownership_limits']
 rejection_ownership=raw['rejection_ownership_limits'];owned_rejected={v['index'] for v in rejection_ownership}
 assert raw['full_validation_complete'] and raw['no_substitutions']
 assert len(accepted)==raw['accepted'] and len(rejected)+len(owned_rejected)==len(raw['rejected_cases'])
 assert rejected|owned_rejected=={v['index'] for v in raw['rejected_cases']}
 assert len(owned_rejected)==len(rejection_ownership) and not (rejected&owned_rejected or accepted&owned_rejected)
 assert all(v['owned_contiguous_source_matches'] and not v['raw_source_parity_claimed'] and v['native_returncode']==0 for v in rejection_ownership)
 assert not (accepted&rejected or accepted&limits or rejected&limits)
 assert accepted|rejected|limits|owned_rejected==set(range(raw['configurations']))
 assert len(raw['safe_source_limits'])==len(limits)
 assert all(v['safe_native_execution'] and not v['numerical_parity_claimed'] for v in raw['safe_source_limits'])
 assert len({v['index'] for v in ownership})==len(ownership)
 assert all(v['index'] in accepted and v['raw_source_discrepancies'] and v['owned_contiguous_source_matches']
  and not v['raw_source_parity_claimed'] for v in ownership)
 assert raw['raw_source_parity_cases']==len(accepted)-len(ownership)
 assert raw['raw_source_parity_groups']==raw['groups']-sum(v['numeric_groups'] for v in ownership)
 metrics=records['checked_metrics_smoke']
 assert metrics['matching_rejections']==metrics['source_rejections']
 assert all(v['safe_native_execution'] and not v['numerical_parity_claimed'] for v in metrics['unsafe_source_graphs'])
 exe=binaries['neighbor_graph_composition_memory']
 process=subprocess.Popen([str(exe)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=process.communicate();peak=peak_memory(process)
 assert process.returncode==0 and 'design: PASS' in stdout and 0<peak<64*1024**2
 memory=dict(status='passed',returncode=process.returncode,peak_working_set_bytes=peak,limit_bytes=64*1024**2,
  avoided_dense_feature_bytes=48000000000,stdout=stdout,stderr=stderr,executable_sha256=sha(exe))
 (OUT/'checked_composition_memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(path)==value for path,value in dict(package['inputs'],**frozen).items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve()
 assert work.name.startswith('fsklearn-neighbor-graph-composition-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 result=dict(status='passed_with_limits',profile='checked',native_suites=cfg.TESTS,
  package_inputs=len(package['inputs']),inputs=frozen,reused_reports=reused,
  composition={key:raw[key] for key in ['configurations','accepted','groups','name_groups',
   'raw_source_parity_cases','raw_source_parity_groups','input_sha256','reference_output_sha256','native_output_sha256']},
  matching_rejections=len(rejected),ownership_boundary_cases=len(ownership)+len(rejection_ownership),accepted_ownership_boundaries=len(ownership),rejected_ownership_boundaries=len(rejection_ownership),source_limits=len(limits),
  retained_metrics={key:metrics[key] for key in ['configurations','defined_accepted','groups','matching_rejections','unsafe_source_accepted']},
  memory=memory,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),
  evidence={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('*') if path.is_file() and path.name not in ['report.json','check.log']})
 (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Graph composition validation passed with documented limits; owned workspace removed',flush=True)


if __name__=='__main__':main()
