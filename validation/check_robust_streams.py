"""Robust covariance stream routes, integer regressions and owned cleanup."""
from pathlib import Path
import hashlib,json,math,os,re,stat,subprocess,sys
import build_robust_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def audit():
 prior=subprocess.run(['git','show','dbe81084:src/sklearn_robust_covariance.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n');current=(ROOT/'src/sklearn_robust_covariance.f90').read_text()
 current=current.replace('  use sklearn_pairwise_distances,only:scipy_mahalanobis\n','')
 original_query=re.search(r'^  function mahalanobis\(.*?^  end function',prior,re.M|re.S)[0]
 changed_query=re.search(r'^  function mahalanobis\(.*?^  end function',current,re.M|re.S)[0]
 assert hashlib.sha256(changed_query.encode()).hexdigest()=='ec8f10f660780b21f2da040cbfd9f8d0d5dfa78b9908a815bf5c65b4e0f61953', 'only the reviewed Source query adapter is allowed'
 current=current.replace(changed_query,original_query)
 current=current.replace('  interface fast_mcd\n    module procedure fast_mcd_seed,fast_mcd_stream\n  end interface\n','')
 a=current.index('  subroutine fast_mcd_seed(');b=current.index('  subroutine fast_mcd_core(',a);current=current[:a]+current[b:]
 current=current.replace('  subroutine fast_mcd_core(x,location,covariance,support,dist,support_fraction,random_state,state)\n    type(legacy_random_state),optional,target,intent(inout)::state\n','  subroutine fast_mcd(x,location,covariance,support,dist,support_fraction,random_state)\n')
 current=current.replace('    type(legacy_random_state),target::local_rng\n    type(legacy_random_state),pointer::rng\n','    type(legacy_random_state) :: rng\n')
 current=current.replace('    if(present(state))then\n      rng=>state\n    else\n      call local_rng%seed(seed);rng=>local_rng\n    end if','    call rng%seed(seed)')
 for name in ['robust_fit','mcd_fit','envelope_fit','envelope_fit_predict']:current=current.replace(name+'(self,x,random_state)',name+'(self,x)')
 current=current.replace('    type(legacy_random_state),optional,target,intent(inout)::random_state\n','')
 current=current.replace('    call fast_mcd_core(x,self%raw_location_','    call fast_mcd(x,self%raw_location_').replace('self%support_fraction,self%random_state,state=random_state)','self%support_fraction,self%random_state)').replace('call self%fit(x,random_state); labels=self%predict(x)','call self%fit(x); labels=self%predict(x)')
 assert current==prior,'only stream integration and the Source squared-query adapter may change'

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items());audit();bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_robust_streams','compare_robust_streams','compare_robust_covariance','compare_fast_mcd_selection','check_fast_mcd_selection_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(script,exe,label,extra=()):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json')),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-3500:]);print(label,'PASS',flush=True);return json.loads((OUT/(label+'.json')).read_bytes())
 direct=run('compare_robust_streams','reference_robust_streams','streams');assert direct['status'] in ['passed','passed_with_certified_boundaries'] and not direct['failures']
 retained=run('compare_robust_covariance','reference_robust_covariance_driver','retained');assert all(c['passed'] for c in retained['checks'])
 raw=run('compare_fast_mcd_selection','reference_fast_mcd_selection_driver','selection',['--allow-singular-certificates']);assert not raw['failures']
 memory=run('check_fast_mcd_selection_memory','reference_fast_mcd_selection_driver','memory');assert memory['passed']
 # Compact deterministic large fixture arrays; preserve small/singular certificates.
 for record in raw['records']:
  data=record.pop('input');record['input_sha256']=hashlib.sha256(data.encode()).hexdigest()
  if not record['differences']:
   for kind in ['expected','actual']:
    if record[kind] is not None:
     for key,value in record[kind].items():
      if len(value)>128:record[kind][key]=dict(length=len(value),sha256_float_json=hashlib.sha256(json.dumps([float(v) for v in value],separators=(',',':')).encode()).hexdigest())
 (OUT/'selection.json').write_text(json.dumps(raw,indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items());assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 count=total=loose=0
 for name in package['binaries']:
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for label in ['streams','retained','selection','probe','partition_probe','cutoff_probe']:
  for suffix in ['.in','.out']:
   p=OUT/(label+suffix)
   if p.exists():assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 report=dict(status='passed_with_recorded_numerical_qualifications' if raw['numerical_certificates'] or direct['boundary_certificates'] else 'passed',native_suites=cfg.TESTS,whole_module_stream_and_query_adapter_audit_from='dbe81084',direct={k:v for k,v in direct.items() if k!='records'},retained_groups=len(retained['checks']),selection={k:v for k,v in raw.items() if k!='records'},memory=memory,inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose,superseded_binaries=json.loads((OUT/'superseded_binary_cleanup.json').read_bytes()) if (OUT/'superseded_binary_cleanup.json').exists() else None),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Robust covariance streams validated; checked executables removed',flush=True)
if __name__=='__main__':main()
