"""MLP borrowed streams, unchanged arithmetic audit and owned artifact cleanup."""
from pathlib import Path
import json,os,re,stat,subprocess,sys
import build_mlp_streams as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def audit():
 prior=subprocess.run(['git','show','66397a31:src/sklearn_neural_network.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_neural_network.f90').read_text()
 names=[base+suffix for base in ['mlpc_fit','mlpc_fit_indicator','mlpr_fit','mlpr_fit_matrix','mlpc_partial_vector','mlpc_partial_indicator','mlpr_partial_vector','mlpr_partial_matrix'] for suffix in ['', '_csr','_csc']]
 for name in names:
  pattern=r'^  subroutine '+name+r'\(([^\n]*)\)\n(.*?)^  end subroutine';m=re.search(pattern,current,re.M|re.S);assert m,name
  assert m[1].endswith(',random_state')
  body=m[2].replace('    type(legacy_random_state),optional,target,intent(inout)::random_state\n','').replace(',random_state=random_state','').replace('call partial_classes(self,classes,present(random_state))','call partial_classes(self,classes)')
  current=current[:m.start()]+'  subroutine '+name+'('+m[1][:-len(',random_state')]+')\n'+body+'  end subroutine'+current[m.end():]
 current=current.replace('  subroutine controls(self,borrowed)\n    logical,optional,intent(in)::borrowed\n    logical::external\n','  subroutine controls(self)\n')
 current=current.replace("    external=.false.;if(present(borrowed))external=borrowed\n    if(.not.external)call require(self%random_state>=0,'MLP random_state must be nonnegative')","    call require(self%random_state>=0,'MLP random_state must be nonnegative')")
 current=current.replace('  subroutine initialize(self,p,outputs,rng,borrowed)\n    logical,intent(in)::borrowed\n','  subroutine initialize(self,p,outputs,rng)\n')
 current=current.replace('allocate(self%layers_(size(sizes)-1)); if(.not.borrowed)call rng%seed(self%random_state)','allocate(self%layers_(size(sizes)-1)); call rng%seed(self%random_state)')
 current=current.replace('  subroutine train(self,x,target,classification,incremental,sparse,random_state)\n    type(legacy_random_state),optional,target,intent(inout)::random_state\n','  subroutine train(self,x,target,classification,incremental,sparse)\n')
 current=current.replace('    type(legacy_random_state),target::local_rng\n    type(legacy_random_state),pointer::rng\n','    type(legacy_random_state) :: rng\n')
 current=current.replace('    rng=>local_rng;if(present(random_state))rng=>random_state\n','')
 current=current.replace('call controls(self,present(random_state))','call controls(self)').replace('if(.not.present(random_state))call rng%seed(self%random_state)','call rng%seed(self%random_state)').replace('call initialize(self,p,size(target,2),rng,present(random_state))','call initialize(self,p,size(target,2),rng)')
 current=current.replace('  subroutine partial_classes(self,classes,borrowed)\n    logical,optional,intent(in)::borrowed\n','  subroutine partial_classes(self,classes)\n').replace('call controls(self,borrowed)','call controls(self)')
 assert current==prior,'only forwarding, stream selection and conditional seeding may change'
 return names

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items());methods=audit();bins={Path(p).stem:Path(p) for p in package['binaries']}
 scripts=['check_mlp_streams','compare_mlp_streams','compare_mlp_csc','compare_mlp_warm','compare_mlp_partial','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');results={}
 for script,exe,label in [('compare_mlp_streams','reference_mlp_streams_driver','streams'),('compare_mlp_csc','reference_mlp_csc_driver','retained_integer')]:
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
  result=json.loads((OUT/(label+'.json')).read_bytes());assert not result['failures'];results[label]={k:v for k,v in result.items() if k not in ['configurations','workflow_configurations']};print(label,'PASS',flush=True)
 process=subprocess.Popen([str(bins['test_mlp_csc']),'memory'],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);stdout,stderr=process.communicate();peak=peak_memory(process)
 assert process.returncode==0 and 0<peak<128*1024**2 and 'Large CSC MLP memory case: PASS' in stdout,(stdout,stderr,peak)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items());assert all(sha(p)==v['sha256'] for p,v in package['binaries'].items())
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 count=total=0
 for name in package['binaries']:
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 report=dict(status='passed',native_suites=cfg.TESTS,methods=methods,baseline='66397a31',whole_module_integration_only_audit=True,results=results,memory=dict(peak_working_set_bytes=peak,limit_bytes=128*1024**2,stdout=stdout,stderr=stderr),inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total)),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('MLP borrowed streams validated; checked executables removed',flush=True)
if __name__=='__main__':main()
