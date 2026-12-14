"""Checked FactorAnalysis noise initialization, reductions, retained fits and cleanup."""
from pathlib import Path
import gzip,json,os,shutil,stat,subprocess,sys,tempfile
import build_factor_reductions as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-factor-reductions-')
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 (OUT/'baseline_factor_analysis.f90').write_bytes(subprocess.check_output(['git','show','917c9b25:src/sklearn_factor_analysis.f90'],cwd=ROOT))
 scripts=['compare_factor_noise','compare_factor_state','compare_factor_counts','compare_factor_variance','compare_factor_options','compare_factor_economy','check_factor_economy_memory']
 validators=[Path(__file__),OUT/'baseline_factor_analysis.f90',ROOT/'validation/check_invalid_inputs.py',*[ROOT/'validation'/(s+'.py') for s in scripts]]
 frozen={str(p):sha(p) for p in validators}
 def run(args,label,allowed=(0,)):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode in allowed,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 archive,=list((work/'consumer/build').rglob('libfactor-reductions-consumer.a'));includes=sorted({p.parent for p in (work/'consumer/build').rglob('*.mod')})
 baseline=work/'baseline';baseline.mkdir(exist_ok=True)
 flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(baseline),*['-I'+str(p) for p in includes],'-J'+str(baseline)]
 obj=baseline/'factor.o';run([cfg.FC,*flags,'-c',OUT/'baseline_factor_analysis.f90','-o',obj],'baseline_module')
 old=baseline/'reference_factor_state_driver.exe'
 run([cfg.FC,*flags,ROOT/'app/reference_factor_state_driver.f90',obj,archive,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',old],'baseline_driver')
 for label,exe in [('baseline',old),('state',bins['reference_factor_state_driver'])]:
  run([sys.executable,ROOT/'validation/compare_factor_state.py','--executable',exe,'--report',OUT/(label+'.json')],label,(0,1))
  data=json.loads((OUT/(label+'.json')).read_text());assert all(v.get('returncode',0)==0 for v in data['records'])
 run([sys.executable,ROOT/'validation/compare_factor_noise.py','--executable',bins['reference_factor_noise_driver'],'--report',OUT/'noise.json'],'noise')
 for script,label in [('compare_factor_counts','counts'),('compare_factor_variance','variance')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins['reference_factor_counts_driver'],'--report',OUT/(label+'.json')],label,(0,1))
  data=json.loads((OUT/(label+'.json')).read_text());assert all(v.get('returncode',0)==0 for v in data['records'])
 run([sys.executable,ROOT/'validation/compare_factor_options.py','--executable',bins['reference_factor_options_driver'],'--profile','checked','--results-dir',OUT/'options'],'options')
 scratch=work/'evidence';scratch.mkdir()
 run([sys.executable,ROOT/'validation/compare_factor_economy.py','--executable',bins['reference_factor_economy_driver'],'--report',scratch/'economy.json','--record-only'],'economy')
 shutil.copy2(scratch/'economy.json',OUT/'economy.json')
 run([sys.executable,ROOT/'validation/check_factor_economy_memory.py','--executable',bins['reference_factor_economy_driver'],'--report',scratch/'memory.json'],'memory')
 shutil.copy2(scratch/'memory.json',OUT/'memory.json')
 for label,exe,args in [('negative_noise',bins['reference_factor_options_driver'],['noise_negative']),('global_negative_noise',bins['invalid_input_driver'],['factor_noise'])]:
  run([exe,*args],label,(1,));assert 'noise variance must be nonnegative' in (OUT/(label+'.log')).read_text()
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 before=json.loads((OUT/'baseline.json').read_text());after=json.loads((OUT/'state.json').read_text());assert before['input_sha256']==after['input_sha256']
 fields=lambda data:{(i,d.get('repeat',-1),d['field']) for i,v in enumerate(data['records']) for d in v['differences']}
 old_fields=fields(before);new_fields=fields(after)
 noise=json.loads((OUT/'noise.json').read_text())
 for label in ['baseline','state','counts','variance']:
  path=OUT/(label+'.json')
  with path.open('rb') as inp,gzip.open(str(path)+'.gz','wb',compresslevel=9) as out:shutil.copyfileobj(inp,out)
  path.unlink()
 r=dict(status='validated_with_recorded_source_differences',native_suites=package['tests'],noise_configurations=noise['configurations'],noise_groups=noise['groups'],noise_difference_groups=noise['difference_groups'],state=dict(configurations=after['configurations'],baseline_failure_cases=len(before['failures']),failure_cases=len(after['failures']),baseline_difference_groups=len(old_fields),difference_groups=len(new_fields),resolved=sorted(old_fields-new_fields),new=sorted(new_fields-old_fields)),inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))
if __name__=='__main__':main()
