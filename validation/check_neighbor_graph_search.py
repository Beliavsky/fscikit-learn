"""Validate checked fpm graph search consumers and clean the owned build."""
from pathlib import Path
import argparse,json,os,shutil,stat,subprocess,sys,tempfile
import build_neighbor_graph_search as cfg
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
 scripts=['build_neighbor_graph_search','check_neighbor_graph_search','compare_neighbor_graph_search',
  'neighbor_graph_search_reference','neighbor_parameter_reference','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(name+'.py')):sha(ROOT/'validation'/(name+'.py')) for name in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],
  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 guards={}
 for guard,diagnostic in [('unknown','unsupported native search parameter'),
  ('dict_child','search estimator has no supported nested parameter'),
  ('uninitialized','parameter DistanceMetric must be initialized'),
  ('bad_type','parameter value must be integer'),('negative_fit','invalid graph n_neighbors')]:
  run=subprocess.run([str(binaries['test_neighbor_graph_search']),guard],capture_output=True,text=True,env=env)
  text=run.stdout+run.stderr
  (OUT/('guard_'+guard+'.log')).write_text(text)
  assert run.returncode and diagnostic in text and 'fscikit-learn:' in text
  assert not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  if guard=='negative_fit':assert 'Setter accepted negative count; validating fit' in text
  guards[guard]=dict(returncode=run.returncode,diagnostic=diagnostic,output=text)
 target=OUT/'reference.json'
 try:reference=json.loads(target.read_bytes())
 except (OSError,ValueError):reference={}
 try:
  reuse=(args.reuse_existing and reference['status']=='passed' and not reference['failures']
   and reference['executable_sha256']==sha(binaries['reference_neighbor_graph_search'])
   and all(sha(path)==value for path,value in reference['inputs'].items()))
 except (OSError,KeyError,ValueError,TypeError):reuse=False
 if not reuse:
  with (OUT/'reference.log').open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation/compare_neighbor_graph_search.py'),
    '--executable',str(binaries['reference_neighbor_graph_search']),'--report',str(target)],
    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(OUT/'reference.log').read_text(errors='replace')[-3000:]
  reference=json.loads(target.read_bytes())
 assert reference['status']=='passed' and not reference['failures']
 assert reference['configurations']==reference['accepted']+reference['matching_rejections']==128
 assert reference['groups']==13*reference['accepted'] and reference['no_reference_substitutions']
 assert set(reference['accepted_indices'])|set(reference['rejected_indices'])==set(range(128))
 exe=binaries['neighbor_graph_composition_memory']
 run=subprocess.Popen([str(exe)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=run.communicate();peak=peak_memory(run)
 assert run.returncode==0 and 'design: PASS' in stdout and 0<peak<64*1024**2
 memory=dict(returncode=run.returncode,peak_working_set_bytes=peak,limit_bytes=64*1024**2,
  avoided_dense_feature_bytes=48000000000,stdout=stdout,stderr=stderr,executable_sha256=sha(exe))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(path)==value for path,value in dict(package['inputs'],**frozen).items())
 assert all(sha(path)==value for path,value in reference['inputs'].items())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve()
 assert work.name.startswith('fsklearn-neighbor-graph-search-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='checked',native_suites=cfg.TESTS,guards=guards,
  package_inputs=len(package['inputs']),inputs=frozen,reference_reused=reuse,
  reference={key:reference[key] for key in ['configurations','accepted','matching_rejections',
   'candidate_fold_fits','groups','input_sha256','reference_output_sha256','native_output_sha256']},
  memory=memory,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),
  evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','check.log']})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Graph transformer search, native suites, guards and wide-CSR memory PASS; owned build removed',flush=True)


if __name__=='__main__':main()
