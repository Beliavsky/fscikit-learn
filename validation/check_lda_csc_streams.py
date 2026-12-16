"""Checked LDA CSC/stream integration, retained oracles and owned cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile,re
import build_lda_csc_streams as cfg
from check_minibatch_sparse_memory import peak_memory
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 prior=subprocess.run(['git','show','ddd5bb5f:src/sklearn_lda.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_lda.f90').read_text()
 current=current.replace('  use sklearn_csc,only:csc_matrix,csr_from_csc\n','').replace('    type(legacy_random_state),pointer,private::borrowed_rng=>null()\n','')
 for method in ['fit','partial_fit','transform','fit_transform','score','perplexity']:
  current=current.replace('    procedure,private::'+method+'_csc\n','').replace(', '+method+'_csc','')
 start=current.index('  subroutine word_width_check(');end=current.index('  function sparse_rows(',start);current=current[:start]+current[end:]
 current=current.replace('    call word_width_check(self,x=x)\n','').replace('    call word_width_check(self,sparse=x)\n','')
 current=re.sub(r"    call require\((?:size\(x,2\)|x%n_cols)==size\(self%components_,2\),'LDA partial_fit feature count differs from fitted vocabulary'\)\n",'',current)
 start=current.index('  real(dp) function approx_bound(');end=current.index('  real(dp) function score(',start)
 current=current[:start]+current[start:end].replace('do j=1,size(x,2)','do j=1,p')+current[end:]
 for name in ['perplexity','perplexity_sparse']:
  pat=re.compile(r'(^  real\(dp\) function '+name+r'\([^\n]*\n)(.*?)(^  end function)',re.M|re.S);m=pat.search(current);assert m
  body=m[2].replace('intent(inout) :: self','intent(in) :: self').replace('call perplexity_data(self,x)','call query(self,x)').replace('call perplexity_sparse_data(self,x)','call sparse_query(self,x)')
  current=current[:m.start()]+m[1]+body+m[3]+current[m.end():]
 start=current.index('  function lda_csc_rows(');end=current.index('  function lda_names(',start);current=current[:start]+current[end:]
 for name in ['controls','initialize','fit','partial_fit','fit_transform','fit_sparse','partial_fit_sparse','fit_transform_sparse']:
  pat=re.compile(r'(^  (?:subroutine|function) '+name+r'\()([^\n]*\n)(.*?)(?=^  end (?:function|subroutine))',re.M|re.S);m=pat.search(current);assert m
  sig=m[2].replace(',random_state)',')');body=m[3].replace('    type(legacy_random_state),optional,target,intent(inout)::random_state\n','')
  body=body.replace('call controls(self,random_state)','call controls(self)').replace('call initialize(self,size(x,2),random_state)','call initialize(self,size(x,2))').replace('call initialize(self,x%n_cols,random_state)','call initialize(self,x%n_cols)').replace('call self%fit(x,random_state)','call self%fit(x)')
  if name=='controls':body=body.replace('if(.not.present(random_state).and..not.associated(self%borrowed_rng))','')
  if name=='initialize':
   body=body.replace('    type(legacy_random_state)::active\n','').replace('gamma100(active)','gamma100(self%rng)')
   body=body.replace('    nullify(self%borrowed_rng)\n    if(present(random_state))then\n      self%borrowed_rng=>random_state;active=random_state\n    else\n      call self%rng%seed(self%random_state);active=self%rng\n    end if','    call self%rng%seed(self%random_state)')
   body=body.replace('    if(associated(self%borrowed_rng))then\n      self%borrowed_rng=active\n    else\n      self%rng=active\n    end if\n','')
  current=current[:m.start()]+m[1]+sig+body+current[m.end():]
 current=current.replace('    if(associated(self%borrowed_rng))then\n      rng=self%borrowed_rng\n    else\n      rng=self%rng\n    end if\n    call e_step(self,x,docs,statistics,rng,sparse)\n    if(associated(self%borrowed_rng))then\n      self%borrowed_rng=rng\n    else\n      self%rng=rng\n    end if','    rng=self%rng; call e_step(self,x,docs,statistics,rng,sparse); self%rng=rng')
 assert current==prior,'existing EM, inference, bounds and gamma arithmetic must remain unchanged'
 scripts=['check_lda_csc_streams','compare_lda_csc_streams','compare_lda_sparse','compare_lda','check_lda_sparse','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(script,exe,name,extra=()):
  with (OUT/(name+'.log')).open('w') as log:
   process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(name+'.json')),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  print(name,'PASS',flush=True);return json.loads((OUT/(name+'.json')).read_bytes())
 guard=subprocess.run([str(bins['test_lda_csc_streams']),'negative_seed'],cwd=ROOT,env=env,text=True,capture_output=True)
 assert guard.returncode==1 and 'LDA random_state must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
 direct=run('compare_lda_csc_streams','reference_lda_csc_streams','direct')
 raw=run('compare_lda_sparse','reference_lda_driver','retained_raw')
 dense=run('compare_lda','reference_lda_driver','retained_dense')
 csr=run('compare_lda','reference_lda_driver','retained_csr',['--sparse-input'])
 guards=run('check_lda_sparse','test_lda_sparse','retained_guards');assert guards['passed']
 exe=bins['test_lda_csc_streams'];process=subprocess.Popen([str(exe),'memory'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 stdout,stderr=process.communicate();peak=peak_memory(process)
 assert process.returncode==0 and 'Large CSC LDA memory case: PASS' in stdout and 0<peak<128*1024**2,(stdout,stderr,peak)
 memory=dict(n_samples=2048,n_features=50000,n_components=3,peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_design_bytes=2048*50000*8,stdout=stdout,stderr=stderr)
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute();assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-lda-csc-streams-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);loose=0
 for name in ['direct.in','direct.out']:
  p=OUT/name
  if p.exists():
   assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose+=p.stat().st_size;p.unlink()
 report=dict(status='passed',native_suites=cfg.TESTS,direct={k:v for k,v in direct.items() if k not in ['records','failures']},retained=dict(raw_sequences=raw['sequences'],raw_groups=raw['groups'],dense_groups=len(dense['checks']),csr_groups=len(csr['checks']),dense_zero_word_corrections=len(dense['zero_word_corrections']),csr_zero_word_corrections=len(csr['zero_word_corrections']),dense_source_roundoff=len(dense['source_roundoff']),csr_source_roundoff=len(csr['source_roundoff'])),memory=memory,retained_guards=guards,equations_baseline='ddd5bb5f',dimensional_fixes=['perplexity resets feature metadata','partial fits retain the component-width check','dense bound iterates supplied columns','observed word indices are checked before gathers'],inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('CSC LDA / retained streams PASS; owned workspace removed',flush=True)
if __name__=='__main__':main()
