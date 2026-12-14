"""Raw RidgeCV eigen/covariance products, retained routes and owned workspace cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_ridge_cv_leverage as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(path)==h for path,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ridge-cv-leverage-')
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 bins={Path(path).stem:Path(path) for path in package['binaries']};old={Path(path).stem:Path(path) for path in package['baseline']['binaries']}
 scripts=['compare_ridge_cv_evr','compare_ridge_cv_gcv_mode','compare_ridge_cv_weights','compare_ridge_cv_scoring','compare_ridge_cv_results','check_minibatch_sparse_memory','compare_ridge_cv_preprocess','compare_numpy_matvec','compare_ridge_eigen_diagonal','fetch_numpy_matvec_reference','compare_ridge_covariance_product','probe_ridge_covariance_selection','fetch_ridge_covariance_reference','probe_ridge_covariance_product','compare_ridge_leverage','probe_ridge_leverage','fetch_ridge_leverage_reference']
 frozen={str(path):sha(path) for path in [Path(__file__),*[ROOT/'validation'/(s+'.py') for s in scripts]]}
 site=Path(sys.executable).parent/'Lib/site-packages'
 for path in [Path(sys.executable),site/'numpy/lib/_function_base_impl.py',site/'numpy/_core/_methods.py',site/'sklearn/utils/_array_api.py']:frozen[str(path)]=sha(path)
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 def run(args,label,retained_report=None):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  if retained_report is None:assert p.returncode==0,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
  else:
   assert retained_report.is_file(),(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
   r=json.loads(retained_report.read_text());assert p.returncode==(1 if r['failures'] else 0),(label,p.returncode)
 run([sys.executable,ROOT/'validation/compare_numpy_matvec.py','--library',bins['numpy_matvec'],'--report',OUT/'direct.json'],'direct')
 run([sys.executable,ROOT/'validation/compare_ridge_eigen_diagonal.py','--library',bins['ridge_eigen_diagonal_checked'],'--library',bins['ridge_eigen_diagonal_optimized'],'--report',OUT/'diagonal.json'],'diagonal')
 run([sys.executable,ROOT/'validation/compare_ridge_covariance_product.py','--library',bins['ridge_covariance_product_checked'],'--library',bins['ridge_covariance_product_optimized'],'--report',OUT/'covariance.json'],'covariance')
 run([sys.executable,ROOT/'validation/compare_ridge_leverage.py','--library',bins['ridge_leverage_checked'],'--library',bins['ridge_leverage_optimized'],'--report',OUT/'leverage.json'],'leverage')
 # Retain complete IEEE preservation with the old module as well.
 baseline=work/'baseline';obj=baseline/'ieee_probe.o';exe=baseline/'ieee_probe.exe'
 mods=sorted({p.parent for p in (work/'consumer/build').rglob('*.mod')});archives=sorted((work/'consumer/build').rglob('*.a'));assert archives
 includes=['-I'+str(baseline),*['-I'+str(p) for p in mods]]
 source=ROOT/'test/test_ridge_eigen_ieee.f90'
 run([cfg.FC,*cfg.FLAGS.split(),'-J'+str(baseline),*includes,'-c',source,'-o',obj],'baseline_ieee_compile')
 run([cfg.FC,*cfg.FLAGS.split(),obj,baseline/'kernel.o',*archives,work/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],'baseline_ieee_link')
 proc=subprocess.run([str(exe)],env=env,text=True,capture_output=True);text=proc.stdout+proc.stderr
 (OUT/'baseline_ieee.log').write_text(text)
 assert proc.returncode==0 and 'Dense/CSR Gram and covariance RidgeCV complete IEEE preservation: PASS' in text and 'SIGFPE' not in text,(proc.returncode,text)
 baseline_ieee=dict(passed=True,returncode=proc.returncode,source_sha256=sha(source),executable_sha256=sha(exe),kernel_sha256=sha(baseline/'kernel.o'),diagnostic='Dense/CSR Gram and covariance RidgeCV complete IEEE preservation: PASS')
 run([sys.executable,ROOT/'validation/compare_ridge_cv_evr.py','--executable',bins['reference_ridge_cv_evr'],'--baseline',old['reference_ridge_cv_evr'],'--report',OUT/'raw.json'],'raw')
 run([sys.executable,ROOT/'validation/compare_ridge_cv_preprocess.py','--executable',bins['reference_ridge_cv_evr'],'--baseline',old['reference_ridge_cv_evr'],'--report',OUT/'larger.json'],'larger')
 for name in ['original','larger']:
  run([sys.executable,ROOT/'validation/probe_ridge_covariance_selection.py','--package',OUT/'package_report.json','--raw',OUT/('raw.json' if name=='original' else 'larger.json'),'--fixtures',name,'--report',OUT/(name+'_selection.json')],name+'_selection')
 retained={}
 for name in ['gcv_mode','weights','scoring','results']:
  reports={}
  for version,binaries in [('baseline',old),('current',bins)]:
   label=name+'_'+version;folder=work/label;folder.mkdir()
   target=folder/'report.json'
   run([sys.executable,ROOT/'validation'/('compare_ridge_cv_'+name+'.py'),'--executable',binaries['reference_ridge_cv_'+name+'_driver'],'--report',target],label,target)
   report=json.loads(target.read_text());(OUT/(label+'.json')).write_text(json.dumps(report,indent=2)+'\n');reports[version]=report
  keys=lambda version:{(d['case'],d['field']) for d in reports[version]['failures']}
  changes=dict(resolved=sorted(keys('baseline')-keys('current')),introduced=sorted(keys('current')-keys('baseline')),retained=sorted(keys('current')&keys('baseline')))
  retained[name]=dict(cases=reports['current']['cases'],groups=reports['current']['groups'],matching_rejections=reports['current']['matching_rejections'],baseline_differences=len(reports['baseline']['failures']),current_differences=len(reports['current']['failures']),changes=changes)
 from check_minibatch_sparse_memory import peak_memory
 p=subprocess.Popen([str(bins['ridge_cv_evr_memory_probe'])],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 stdout,stderr=p.communicate();peak=peak_memory(p)
 assert p.returncode==0 and 'Large Gram/covariance EVR RidgeCV: PASS' in stdout,(stdout,stderr)
 assert 0<peak<128*1024**2,peak
 memory=dict(passed=True,n=128,p=200000,covariance_n=200000,covariance_p=4,peak_working_set_bytes=peak,limit_bytes=128*1024**2,avoided_dense_design_bytes=128*200000*8,stdout=stdout,stderr=stderr,executable_sha256=sha(bins['ridge_cv_evr_memory_probe']))
 (OUT/'memory.json').write_text(json.dumps(memory,indent=2)+'\n')
 assert all(sha(path)==h for path,h in dict(package['inputs'],**frozen).items())
 artifacts={str(path.relative_to(work)):dict(sha256=sha(path),bytes=path.stat().st_size) for name in ['gcv_mode','weights','scoring','results'] for version in ['baseline','current'] for path in (work/(name+'_'+version)).rglob('*') if path.is_file()}
 (OUT/'case_artifacts.json').write_text(json.dumps(artifacts,indent=2)+'\n')
 leverage=json.loads((OUT/'leverage.json').read_text());covariance=json.loads((OUT/'covariance.json').read_text());direct=json.loads((OUT/'direct.json').read_text());diagonal=json.loads((OUT/'diagonal.json').read_text());raw=json.loads((OUT/'raw.json').read_text());larger=json.loads((OUT/'larger.json').read_text())
 r=dict(status='validated_with_recorded_raw_differences' if any(v['difference_groups'] for v in leverage['records'].values()) or any(v['difference_groups'] for v in covariance['records'].values()) or any(v['difference_groups'] for v in diagonal['records'].values()) or direct['difference_groups'] or raw['records']['current']['difference_groups'] or larger['records']['current']['difference_groups'] or any(v['current_differences'] for v in retained.values()) else 'passed',native_suites=package['tests'],raw={key:{field:record[field] for field in ['groups','difference_groups','difference_counts']} for key,record in raw['records'].items()},changes=raw['changes'],retained=retained,memory=memory,inputs=frozen,evidence={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('*') if path.is_file() and path.name not in ['report.json','audit_report.json']})
 r['leverage']={label:{key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']} for label,record in leverage['records'].items()}
 r['covariance']={label:{key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']} for label,record in covariance['records'].items()}
 r['diagonal']={label:{key:record[key] for key in ['groups','exact_groups','difference_groups','difference_counts','native_output_sha256']} for label,record in diagonal['records'].items()}
 r['direct']={key:direct[key] for key in ['configurations','groups','exact_groups','difference_groups','difference_counts','input_sha256','reference_output_sha256','native_output_sha256']}
 r['baseline_ieee']=baseline_ieee
 r['larger']={label:{key:record[key] for key in ['groups','difference_groups','difference_counts']} for label,record in larger['records'].items()}
 r['larger_changes']=larger['changes']
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   path=Path(base)/name;info=path.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,path
   if path.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({key:value for key,value in r.items() if key not in ['inputs','evidence','changes','larger_changes']},indent=2))

if __name__=='__main__':main()
