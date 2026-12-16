"""Audit borrowed MDS/SMACOF RNG semantics, retain seeded behavior, clean owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile
import build_mds_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_mds_random_state','compare_mds_random_state','compare_smacof','check_smacof_invalid_inputs','compare_mds_composition']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 records={};guards={}
 messages=dict(asymmetry='SMACOF dissimilarities must be symmetric',shape='MDS dissimilarities must be square',seed_zero='SMACOF random_state must be nonnegative',infinite_eps='invalid MDS tolerance',smacof_infinite_eps='SMACOF eps must be finite and nonnegative',init_shape='MDS initial sample count mismatch',nonmetric_zero='nonmetric SMACOF requires nonzero upper-triangle dissimilarities')
 for name,message in messages.items():
  run=subprocess.run([str(bins['test_mds_contract']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and 'fscikit-learn:' in output and message in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
 commands=[('direct','compare_mds_random_state','reference_mds_random_state',[]),('seeded_function','compare_smacof','reference_smacof_driver',[]),('seeded_estimator','compare_smacof','reference_smacof_driver',['--estimator']),('invalid','check_smacof_invalid_inputs','reference_smacof_invalid_driver',[]),('composition','compare_mds_composition','reference_mds_composition_driver',[])]
 for name,script,exe,extra in commands:
  target=OUT/(name+'.json') if name!='composition' else OUT/name
  command=[sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--results-dir' if name=='composition' else '--report',str(target),*extra]
  with (OUT/(name+'.log')).open('w')as log:run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads((target/'report.json' if name=='composition' else target).read_bytes())
  assert not record.get('failures',[]) and not record.get('differences',[])
  records[name]={k:record[k] for k in ['status','configurations','fits','groups','successful_fits','source_rejections','count','max_scaled_error','input_sha256','native_output_sha256']if k in record}
  if isinstance(record.get('cases'),list):records[name]['cases']=len(record['cases'])
  print(name,records[name],flush=True)
 assert records['direct']['configurations']==480 and records['direct']['fits']==1440
 assert all(records[k]['configurations']==2943 for k in ['seeded_function','seeded_estimator'])
 assert records['invalid']['count']==16
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-mds-random-state-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('MDS borrowed random states and retained contracts PASS; owned build removed',flush=True)

if __name__=='__main__':main()
