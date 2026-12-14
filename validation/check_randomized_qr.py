"""Checked shared randomized SVD, before/after raw outputs and bounded evidence."""
from pathlib import Path
import gzip,json,os,shutil,stat,subprocess,sys,tempfile
import build_randomized_qr as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-qr-')
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 scripts=['compare_randomized_range','compare_economy_qr','compare_randomized_economy','compare_randomized_svd_public','check_randomized_svd_public_invalid','check_randomized_svd_public_memory','check_minibatch_sparse_memory','compare_pca_solvers','compare_minibatch_dictionary','compare_kernel_randomized','compare_factor_state','compare_truncated_sparse']
 (OUT/'baseline_randomized_svd_core.f90').write_bytes(subprocess.check_output(['git','show','763366df:src/sklearn_randomized_svd_core.f90'],cwd=ROOT))
 validators=[Path(__file__),ROOT/'app/reference_randomized_range_driver.f90',OUT/'baseline_randomized_svd_core.f90',*[ROOT/'validation'/(s+'.py') for s in scripts]]
 frozen={str(p):sha(p) for p in validators}
 def run(args,label,allowed=(0,)):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode in allowed,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 archive,=list((work/'consumer/build').rglob('librandomized-qr-consumer.a'))
 includes=sorted({p.parent for p in (work/'consumer/build').rglob('*.mod')});baseline=work/'baseline';baseline.mkdir(exist_ok=True)
 flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(baseline),*['-I'+str(p) for p in includes],'-J'+str(baseline)]
 obj=baseline/'core.o';run([cfg.FC,*flags,'-c',OUT/'baseline_randomized_svd_core.f90','-o',obj],'baseline_module')
 for driver,label in [('reference_randomized_svd_public_driver','baseline'),('reference_factor_state_driver','factor_baseline')]:
  old=baseline/(driver+'.exe')
  run([cfg.FC,*flags,ROOT/'app'/(driver+'.f90'),obj,archive,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',old],label+'_driver')
  script='compare_randomized_economy.py' if label=='baseline' else 'compare_factor_state.py'
  run([sys.executable,ROOT/'validation'/script,'--executable',old,'--report',OUT/(label+'.json')],label,(0,) if label=='baseline' else (0,1))
 range_exe=work/'reference_randomized_range_driver.exe'
 run([cfg.FC,*flags,ROOT/'app/reference_randomized_range_driver.f90',archive,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',range_exe],'range_driver')
 run([sys.executable,ROOT/'validation/compare_randomized_range.py','--executable',range_exe,'--report',OUT/'range.json','--profile','checked'],'range')
 run([sys.executable,ROOT/'validation/compare_economy_qr.py','--executable',bins['reference_economy_qr_driver'],'--report',OUT/'qr.json'],'qr')
 run([sys.executable,ROOT/'validation/compare_randomized_economy.py','--executable',bins['reference_randomized_svd_public_driver'],'--report',OUT/'direct.json'],'direct')
 run([sys.executable,ROOT/'validation/compare_randomized_svd_public.py','--executable',bins['reference_randomized_svd_public_driver'],'--profile','checked','--report',OUT/'public.json'],'public')
 for script,driver,label in [('check_randomized_svd_public_invalid','randomized_svd_public_invalid_driver','guards'),('check_randomized_svd_public_memory','randomized_svd_public_sparse_memory_probe','memory'),('compare_truncated_sparse','reference_truncated_sparse_driver','truncated')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--report',OUT/(label+'.json')],label)
 run([sys.executable,ROOT/'validation/compare_pca_solvers.py','--executable',bins['reference_pca_solvers_driver'],'--profile','checked','--results-dir',OUT/'pca'],'pca')
 code="import sys;from pathlib import Path;sys.path.insert(0,'validation');import compare_minibatch_dictionary as v;v.RESULTS=Path("+repr(str(OUT/'minibatch'))+");sys.argv=['compare_minibatch_dictionary','--executable',"+repr(str(bins['reference_minibatch_dictionary_driver']))+"];v.main()"
 run([sys.executable,'-c',code],'minibatch')
 for script,driver,label in [('compare_kernel_randomized','reference_kernel_randomized_driver','kernel'),('compare_factor_state','reference_factor_state_driver','factor')]:
  run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',bins[driver],'--report',OUT/(label+'.json')],label,(0,1))
  data=json.loads((OUT/(label+'.json')).read_text())
  assert all(not any(d in ['acceptance','abnormal_native_exit'] for d in v['differences']) and v.get('returncode',0) in [0,1] for v in data['records'])
 # Retain full diagnostics losslessly without loose repeated arrays.
 for label in ['kernel','factor','factor_baseline']:
  path=OUT/(label+'.json')
  with path.open('rb') as inp,gzip.open(str(path)+'.gz','wb',compresslevel=9) as out:shutil.copyfileobj(inp,out)
  path.unlink()
 for suffix in ['.in','.out']:
  p=OUT/('kernel'+suffix)
  if p.exists():p.unlink()
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 before=json.loads((OUT/'baseline.json').read_text());after=json.loads((OUT/'direct.json').read_text())
 assert before['input_sha256']==after['input_sha256'] and before['configurations']==after['configurations']
 fields=lambda r:{(d['index'],d['field']) for d in r['differences']}
 r=dict(status='validated_with_recorded_source_differences',native_suites=package['tests'],configurations=after['configurations'],groups=after['groups'],baseline_difference_groups=len(fields(before)),difference_groups=len(fields(after)),resolved_groups=len(fields(before)-fields(after)),new_groups=len(fields(after)-fields(before)),inputs=frozen,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['inputs','evidence']},indent=2))
if __name__=='__main__':main()
