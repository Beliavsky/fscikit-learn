"""Audit Dummy None guards, run checked comparisons and clean owned artifacts."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_dummy_search as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 old=subprocess.check_output(['git','show','dfc1e3f7:src/sklearn_dummy.f90'],cwd=ROOT,text=True)
 expected=old.replace('    logical::sparse_output_=.false.','    logical::sparse_output_=.false.,constant_is_none=.false.')
 expected=expected.replace('    logical::fitted_=.false.','    logical::fitted_=.false.,constant_is_none=.false.,quantile_is_none=.false.')
 split=expected.index('  subroutine reg_fit_core');head,tail=expected[:split],expected[split:]
 needle="\n    if(self%strategy=='constant')then"
 assert head.count(needle)==2
 head=head.replace(needle,needle+"\n      call require(.not.self%constant_is_none,'dummy classifier constant must not be None')")
 tail=tail.replace(needle,needle+"\n      call require(.not.self%constant_is_none,'dummy regressor constant must not be None')",1)
 needle="    q=self%quantile;if(self%strategy=='median')q=.5_dp"
 assert tail.count(needle)==1
 tail=tail.replace(needle,"    call require(.not.self%quantile_is_none.or.self%strategy/='quantile','dummy quantile must not be None')\n"+needle,1)
 assert (ROOT/'src/sklearn_dummy.f90').read_text()==head+tail
 changed=set(subprocess.check_output(['git','diff','--name-only','dfc1e3f7','--','src'],cwd=ROOT,text=True).splitlines())
 required={'src/sklearn_dummy.f90','src/sklearn_feature_composition.f90','src/sklearn_search_adapters.f90','src/sklearn_matrix_models.f90'}
 assert changed in [required,required|{'src/sklearn_dummy_search.f90'}],changed
 return dict(baseline='dfc1e3f7',dummy_changes_only_none_state_and_four_guards=True,numerical_arithmetic_unchanged=True)

def main():
 reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for script in ['check_dummy_search','compare_dummy_search','check_dummy_search_guards','compare_dummy_extended']:
  p=ROOT/'validation'/(script+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');results={}
 for label,script,exe in [('composition','compare_dummy_search','reference_dummy_search'),('guards','check_dummy_search_guards','test_dummy_search'),('retained','compare_dummy_extended','reference_dummy_extended_driver')]:
  with (OUT/(label+'.log')).open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-6000:])
  r=json.loads((OUT/(label+'.json')).read_bytes())
  if label=='retained':assert r['groups']>0
  else:assert r['status']=='passed'
  results[label]=r;print(label,'PASS',flush=True)
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for name in ['composition.in','composition.out']:
  p=OUT/name;assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose,total_logical_bytes=package['workspace_cleanup']['logical_bytes']+total+loose)
 report=dict(status='passed',audit=reviewed,native_suites=cfg.TESTS,inputs=frozen,results={k:{a:b for a,b in v.items() if a not in ['records','configuration_inventory']} for k,v in results.items()},cleanup=cleanup,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Dummy search validated; checked artifacts removed',flush=True)
if __name__=='__main__':main()
