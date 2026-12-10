"""Validate configured RFE/RFECV bases, retaining the raw near-zero OLS ranking difference.

First run results/recursive_configured/package_preflight.py and Source generators.
The raw comparer still exits nonzero for any numerical mismatch. This controller
records the known failure separately from passing native integration checks.
"""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/recursive_configured_formal'
PROTOTYPE=ROOT/'validation/results/recursive_configured'
MODULES=['sklearn_recursive_selection','sklearn_feature_selection','sklearn']
TESTS=['test_recursive_configured','test_recursive_parameters','test_recursive_general','test_recursive_sparse','test_recursive_selection','test_selection','test_pipeline_selection',
       'test_pipeline','test_search','test_sequential_composition','test_sparse_model_selection']
DRIVERS=['reference_recursive_configured_driver','reference_recursive_parameters_driver','reference_recursive_sparse_driver','reference_recursive_selection_driver','invalid_input_driver']
GUARDS={'unfitted':'RFE has no fitted regression estimator','bad_shape':'RFE feature count mismatch',
 'bad_csr':'compressed sparse first pointer must be one','bad_target':'X and y sample counts differ',
 'dense_only':'RFE estimator has no native sparse fit',
 'missing_importance':'RFE auto importance requires coef_ or feature_importances_'}
GENERAL_GUARDS={'missing_importance':'RFE auto importance requires coef_ or feature_importances_',
 'wrong_getter':'RFE estimator has no coef_','missing_callback':'RFE importance callback is unassociated',
 'bad_callback':'RFE importance feature count mismatch','real_class':'RFE class targets must be integral',
 'no_proba':'voting base does not support probabilities'}
PARAMETER_GUARDS={'fraction_zero':'RFE feature fraction must lie in (0,1]',
 'fraction_large':'RFE feature fraction must lie in (0,1]','fraction_nan':'RFE feature fraction must be finite',
 'direct_bad_fraction':'RFE feature fraction must lie in (0,1]','bad_fit_names':'RFE feature name count mismatch',
 'unfitted_names':'RFE is not fitted','bad_query_names':'RFE feature name count mismatch',
 'changed_names':'RFE input feature names differ from fitted names','tiny_ridge':'X must be nonempty',
 'empty_inverse':'X must be nonempty'}
CONFIGURED_GUARDS={**{name:'RFE estimator is unallocated'for name in[
 'missing_dense_real','missing_dense_integer','missing_csr_real','missing_csr_integer','missing_csc_real','missing_csc_integer','missing_cv']},
 'unsupported_constructor':'unsupported RFE regression estimator'}
def validate_zero_rejection(case,path):
 parts=case['case'].split('_');kind,storage=int(parts[2]),int(parts[3])
 message=('X must be nonempty'if storage==0 else('StandardScaler CSR input must be nonempty'if kind==0 else'logistic sparse fit shape mismatch'))
 assert '0 feature'in case['raw_rejection']['message']and message in Path(path).read_text(),case['case']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
canonical=lambda v:json.dumps(v,sort_keys=True)

def main():
 OUT.mkdir(exist_ok=True)
 package_path=PROTOTYPE/'package_report.json';package=read(package_path)
 assert package['status']=='passed'and all(sha(p)==h for p,h in package['inputs'].items())
 assert 'Configured recursive selection: PASS'in(PROTOTYPE/'package.log').read_text()
 work=Path(package['workspace']);consumer=work/'consumer'
 assert sha(consumer/'app/main.f90')==sha(ROOT/'test/test_recursive_configured.f90')
 cache=PROTOTYPE/'reference/report.json';source=read(cache);provenance=read(PROTOTYPE/'reference_provenance.json')
 assert provenance['cache_sha256']==sha(cache)
 assert provenance['generator_sha256']==sha(ROOT/'validation/compare_recursive_configured.py')
 assert provenance['driver_sha256']==sha(ROOT/'app/reference_recursive_configured_driver.f90')
 sources=read(ROOT/'validation/recursive_configured_sources.json')['sources']
 assert sources==provenance['source_hashes']and all(sha(p)==h for p,h in sources.items())
 assert len(source['cases'])==240 and source['source_calls']==240 and not source['matching_rejections'] and source['status']=='passed'and not source['failures']
 parameters_cache=ROOT/'validation/results/recursive_parameters/reference/report.json';parameters_source=read(parameters_cache)
 parameters_provenance=read(ROOT/'validation/results/recursive_parameters/reference_provenance.json')
 assert sha(parameters_cache)==parameters_provenance['cache_sha256']
 assert sha(ROOT/'validation/compare_recursive_parameters.py')==parameters_provenance['generator_sha256']
 assert sha(ROOT/'app/reference_recursive_parameters_driver.f90')==parameters_provenance['driver_sha256']
 for case in parameters_source['cases']:
  if not case['accepted']:validate_zero_rejection(case,parameters_cache.parent/(case['case']+'_rejection.txt'))
 old_cache=ROOT/'validation/results/recursive_sparse/reference/report.json';old_source=read(old_cache)
 tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
 paths=[ROOT/p for p in tracked if p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
  or p.startswith('validation/')and p.endswith('.py')or p in['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md']]
 paths += [ROOT/p for p in['validation/check_recursive_configured.py','validation/compare_recursive_configured.py',
  'validation/recursive_configured_sources.json','test/test_recursive_configured.f90','app/reference_recursive_configured_driver.f90']]
 paths += [cache,PROTOTYPE/'reference_provenance.json',old_cache,PROTOTYPE/'source_edges.json',
  package_path,PROTOTYPE/'package.log',PROTOTYPE/'initial_constructor_failure.json',PROTOTYPE/'initial_constructor_build.log',PROTOTYPE/'initial_constructor_test.f90',
  PROTOTYPE/'constructor_runtime_failure/record.json',parameters_cache,ROOT/'validation/results/recursive_parameters/reference_provenance.json']
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o';paths += [fc,shim]
 frozen={str(p):sha(p)for p in paths}
 r={'status':'running','workspace':str(work),'inputs':frozen,'source_hashes':sources,'artifacts':{},'binaries':{},'profiles':{}}
 def save():(OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 def run(command,label,expected=0):
  with(OUT/(label+'.log')).open('w')as log:
   p=subprocess.run(list(map(str,command)),cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode!=expected:
   r.update(status='failed',failure_log=str(OUT/(label+'.log')));save()
   raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 def record(exe):r['binaries'][str(exe)]={'sha256':sha(exe),'bytes':exe.stat().st_size};save()
 deps=work/'formal_deps';deps.mkdir(exist_ok=True)
 archives=list((consumer/'build').rglob('librecursive-configured-consumer.a'));assert len(archives)==1
 for path,name in[(archives[0],'dependency.a'),(shim,'windows_locale_copy.o')]+[(p,p.name)for p in(consumer/'build').rglob('*.mod')]:
  dst=deps/name;shutil.copyfile(path,dst);r['artifacts'][str(dst)]=sha(dst)
 for exe in(consumer/'build').rglob('*.exe'):record(exe)
 sys.path.insert(0,str(ROOT/'validation'));from check_invalid_inputs import CASES
 checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
 for profile in['checked','optimized']:
  folder=work/profile;folder.mkdir(exist_ok=True)
  current={'status':'running','tests':[],'guards':[],'references':[]};r['profiles'][profile]=current;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  objects=[]
  for name in MODULES:
   obj=folder/(name+'.o');run([fc,*flags,*(['-O3']if profile=='optimized'else checked),'-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
   assert sha(folder/(name+'.mod'))==sha(deps/(name+'.mod')),name
   objects.append(obj);r['artifacts'][str(obj)]=sha(obj)
  for name in TESTS+DRIVERS:
   exe=folder/(name+'.exe');source_file=ROOT/('test'if name in TESTS else'app')/(name+'.f90')
   run([fc,*flags,*checked,source_file,*objects,deps/'dependency.a',shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
   record(exe)
   if name in TESTS:
    run([exe],profile+'_'+name);current['tests'].append({'name':name,'passed':True});save()
  def reject(binary,case,message):
   p=subprocess.run([str(binary),case],env=env,capture_output=True,text=True);output=p.stdout+p.stderr
   log=OUT/(profile+'_guard_'+binary.stem+'_'+case+'.log');log.write_text(output)
   assert p.returncode!=0 and'fscikit-learn:'in output and message in output and'Fortran runtime error'not in output and'SIGFPE'not in output,(case,output)
   r['artifacts'][str(log)]=sha(log)
   current['guards'].append({'binary':binary.name,'case':case,'passed':True,'log':str(log)});save()
  for case,message in CASES.items():
   if case.startswith(('rfe_','rfecv_')):reject(folder/'invalid_input_driver.exe',case,message)
  for case,message in GUARDS.items():reject(folder/'test_recursive_sparse.exe',case,message)
  for case,message in GENERAL_GUARDS.items():reject(folder/'test_recursive_general.exe',case,message)
  for case,message in PARAMETER_GUARDS.items():reject(folder/'test_recursive_parameters.exe',case,message)
  for case,message in CONFIGURED_GUARDS.items():reject(folder/'test_recursive_configured.exe',case,message)
  if profile=='checked':
   altered=read(cache);altered['cases'][0]['input_sha256']='0'*64
   negative_cache=folder/'altered_cache.json';negative_cache.write_text(json.dumps(altered))
   negative_dir=folder/'cache_negative_control'
   run([sys.executable,ROOT/'validation/compare_recursive_configured.py','--executable',folder/'reference_recursive_configured_driver.exe',
    '--results-dir',negative_dir,'--reference-cache',negative_cache],profile+'_cache_negative',expected=1)
   assert 'cache input mismatch'in(OUT/(profile+'_cache_negative.log')).read_text()
   assert not list(negative_dir.glob('*_actual.txt'))
   current['cache_negative_control']='altered input hash rejected before native execution';save()
  general_dir=folder/'configured'
  run([sys.executable,ROOT/'validation/compare_recursive_configured.py','--executable',folder/'reference_recursive_configured_driver.exe',
   '--results-dir',general_dir,'--reference-cache',cache],profile+'_configured')
  general_path=general_dir/'report.json';general=read(general_path)
  assert general['status']=='passed'and not general['failures']and general['source_calls']==0 and general['cache_hits']==240 and not general['matching_rejections']
  assert len(general['cases'])==240
  for a,b in zip(general['cases'],source['cases']):
   assert a['case']==b['case']and a['input_sha256']==b['input_sha256']==sha(general_dir/(a['case']+'.txt'))
   assert a['accepted']==b['accepted']
   if a['accepted']:
    assert canonical(a['raw_reference'])==canonical(b['raw_reference'])
    assert a['actual_sha256']==sha(general_dir/(a['case']+'_actual.txt'))
   else:
    assert a['raw_rejection']==b['raw_rejection']
    rejection=general_dir/(a['case']+'_rejection.txt');validate_zero_rejection(a,rejection)
    r['artifacts'][str(rejection)]=sha(rejection)
  current['references'].append({'name':'configured','report':str(general_path),'sha256':sha(general_path),'status':'passed'});save()
  parameters_dir=folder/'parameters'
  run([sys.executable,ROOT/'validation/compare_recursive_parameters.py','--executable',folder/'reference_recursive_parameters_driver.exe',
   '--results-dir',parameters_dir,'--reference-cache',parameters_cache],profile+'_parameters')
  parameters_path=parameters_dir/'report.json';data=read(parameters_path)
  assert data['status']=='passed'and not data['failures']and data['source_calls']==0 and data['cache_hits']==540
  assert len(data['cases'])==540 and len(data['matching_rejections'])==36
  for a,b in zip(data['cases'],parameters_source['cases']):
   assert a['case']==b['case']and a['input_sha256']==b['input_sha256']==sha(parameters_dir/(a['case']+'.txt'))
   assert a['accepted']==b['accepted']
   if a['accepted']:
    assert canonical(a['raw_reference'])==canonical(b['raw_reference'])
    assert a['actual_sha256']==sha(parameters_dir/(a['case']+'_actual.txt'))
   else:
    assert a['raw_rejection']==b['raw_rejection']
    rejection=parameters_dir/(a['case']+'_rejection.txt');validate_zero_rejection(a,rejection)
    r['artifacts'][str(rejection)]=sha(rejection)
  current['references'].append({'name':'parameters','report':str(parameters_path),'sha256':sha(parameters_path),'status':'passed'});save()
  result_dir=folder/'raw';run([sys.executable,ROOT/'validation/compare_recursive_sparse.py','--executable',folder/'reference_recursive_sparse_driver.exe',
   '--results-dir',result_dir,'--reference-cache',old_cache],profile+'_raw',expected=1)
  report_path=result_dir/'report.json';data=read(report_path)
  assert data['status']=='failed'and data['source_calls']==0 and data['cache_hits']==300
  assert canonical(data['failures'])==canonical(old_source['failures'])
  assert len(data['cases'])==300
  for a,b in zip(data['cases'],old_source['cases']):
   assert a['case']==b['case']and a['input_sha256']==b['input_sha256']==sha(result_dir/(a['case']+'.txt'))
   assert canonical(a['raw_reference'])==canonical(b['raw_reference'])
   assert a['actual_sha256']==sha(result_dir/(a['case']+'_actual.txt'))
  current['references'].append({'name':'raw','report':str(report_path),'sha256':sha(report_path),'status':'one_retained_strict_difference'})
  legacy=folder/'legacy';run([sys.executable,ROOT/'validation/compare_recursive_selection.py','--executable',folder/'reference_recursive_selection_driver.exe',
   '--results-dir',legacy],profile+'_legacy')
  report_path=legacy/'recursive_selection.json';data=read(report_path)
  assert len(data['checks'])==1132 and all(c['passed']for c in data['checks'])
  current['references'].append({'name':'legacy','report':str(report_path),'sha256':sha(report_path),'status':'passed'})
  current['status']='integration_passed_with_retained_numerical_difference';save()
  print(profile+': eleven native suites, rejection guards, 240 configured cases, 540 parameter cases and 1132 legacy groups PASS; old raw ranking difference retained',flush=True)
 for key in['inputs','source_hashes','artifacts']:assert all(sha(p)==h for p,h in r[key].items()),key
 assert all(sha(p)==v['sha256']for p,v in r['binaries'].items())
 r.update(status='integration_passed_with_retained_numerical_difference',optimized_scope=MODULES);save()
 print('Frozen Source, fixture, dependency and binary hashes PASS',flush=True)
if __name__=='__main__':main()
