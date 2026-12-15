"""Validate checked fpm graph search consumers and clean the owned build."""
from pathlib import Path
import argparse,json,os,shutil,stat,subprocess,sys,tempfile
import build_density_metrics as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reuse-existing',action='store_true');args=ap.parse_args()
 if args.reuse_existing:package=json.loads((OUT/'package_report.json').read_bytes())
 else:package=cfg.build()
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(path)==value for path,value in package['inputs'].items())
 binaries={Path(path).stem:Path(path) for path in package['binaries']}
 assert all(sha(path)==package['binaries'][str(path)]['sha256'] for path in binaries.values())
 scripts=['build_density_metrics','check_density_metrics','compare_density_metrics','density_metric_reference','compare_density_search','density_search_reference','compare_density_extended','compare_image_graph','build_lof_metrics','check_lof_metrics','compare_lof_metrics','lof_metric_reference','compare_sparse_lof','compare_sparse_neighbors','build_radius_algorithms','check_radius_algorithms','compare_radius_algorithms','radius_algorithm_reference','compare_radius_search','radius_search_reference','build_knn_algorithms','check_knn_algorithms','compare_knn_algorithms','knn_algorithm_reference',
  'compare_knn_search','knn_search_reference','compare_neighbor_graph_search','neighbor_graph_search_reference',
  'neighbor_graph_composition_reference','neighbor_parameter_reference','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(name+'.py')):sha(ROOT/'validation'/(name+'.py')) for name in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],
  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={}
 for guard,diagnostic in [('kd_metric','metric is not supported by KDTree'),('variance_missing','SEuclidean requires V'),
  ('variance_length','SEuclidean V length differs from features'),('callback_missing','pyfunc requires func')]:
  run=subprocess.run([str(binaries['test_density_metrics']),guard],capture_output=True,text=True,env=env)
  text=run.stdout+run.stderr;(OUT/('guard_'+guard+'.log')).write_text(text)
  assert run.returncode and diagnostic in text and 'fscikit-learn:' in text,(guard,text)
  assert not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[guard]=dict(returncode=run.returncode,diagnostic=diagnostic,output=text)
 records={}
 def run_check(script,executable,target,options=()):
  path=OUT/(target+'.json')
  try:cached=json.loads(path.read_bytes())
  except (OSError,ValueError):cached={}
  try:reuse=(args.reuse_existing and cached['status'] in ['passed','passed_with_limits'] and not cached['failures'] and cached['executable_sha256']==sha(binaries[executable]) and all(sha(p)==v for p,v in cached['inputs'].items()))
  except (KeyError,OSError,ValueError,TypeError):reuse=False
  if not reuse:
   with (OUT/(target+'.log')).open('w') as log:
    process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(binaries[executable]),'--report',str(path),*options],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   assert process.returncode==0,(target,(OUT/(target+'.log')).read_text(errors='replace')[-2500:])
   cached=json.loads(path.read_bytes())
  assert cached['status'] in ['passed','passed_with_limits'] and not cached['failures'],target
  assert all(sha(p)==v for p,v in cached['inputs'].items())
  records[target]=cached;print(target,cached['status'],flush=True)
 run_check('compare_density_metrics','reference_density_metrics','direct_smoke',['--smoke'])
 run_check('compare_density_metrics','reference_density_metrics','direct')
 run_check('compare_density_search','reference_density_search','search')
 run_check('compare_lof_metrics','reference_lof_metrics','retained_lof_smoke',['--smoke'])
 run_check('compare_knn_algorithms','reference_knn_algorithms','retained_knn_smoke',['--smoke'])
 run_check('compare_radius_algorithms','reference_radius_algorithms','retained_radius_smoke',['--smoke'])
 run_check('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_graph_search')
 direct=records['direct'];assert direct['scope']=='full' and direct['verification_complete']
 assert direct['accepted']+direct['matching_rejections']==direct['configurations']==13392
 assert direct['groups']==12*direct['accepted'] and direct['no_reference_substitutions']
 search=records['search'];assert search['accepted']+search['matching_rejections']==search['configurations']==192
 assert search['groups']==12*search['accepted'] and search['no_reference_substitutions']
 legacy_path=OUT/'retained_density.json'
 with (OUT/'retained_density.log').open('w') as log:
  process=subprocess.run([sys.executable,str(ROOT/'validation/compare_density_extended.py'),'--executable',str(binaries['reference_density_extended_driver']),
   '--report',str(legacy_path),'--profile','checked'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert process.returncode==0,('retained KDE',(OUT/'retained_density.log').read_text(errors='replace')[-2500:])
 legacy=json.loads(legacy_path.read_bytes())
 assert all(sha(p)==v for p,v in legacy['reference_binary_sha256'].items())
 assert all(sha(ROOT/'validation/compare_density_extended.py')==legacy['validator_sha256'] for _ in [0])
 exe=binaries['neighbor_graph_composition_memory']
 run=subprocess.Popen([str(exe)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=run.communicate();peak=peak_memory(run)
 assert run.returncode==0 and 'design: PASS' in stdout and 0<peak<64*1024**2
 memory=dict(returncode=run.returncode,peak_working_set_bytes=peak,limit_bytes=64*1024**2,
  avoided_dense_feature_bytes=48000000000,stdout=stdout,stderr=stderr,executable_sha256=sha(exe))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(path)==value for path,value in dict(package['inputs'],**frozen).items())
 assert all(sha(path)==value for record in records.values() for path,value in record['inputs'].items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve()
 assert work.name.startswith('fsklearn-density-metrics-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='checked',native_suites=cfg.TESTS,guards=guards,
  package_inputs=len(package['inputs']),inputs=frozen,
  comparisons={name:{key:record[key] for key in ['configurations','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256']} for name,record in records.items()},
  retained_density={k:legacy[k] for k in ['fixtures','input_sha256','executable_sha256','roundoff_certificates','rejections']},memory=memory,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),
  evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','check.log']})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('KDE metrics, typed searches, native suites, guards and wide-CSR memory PASS; owned build removed',flush=True)


if __name__=='__main__':main()
