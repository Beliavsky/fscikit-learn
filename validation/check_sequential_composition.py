"""Reproduce configured SFS Pipeline/search and retained selector validation."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/sequential_composition_formal'
PROTOTYPE=ROOT/'validation/results/sequential_composition'
MODULES=['sklearn_sequential_selection','sklearn_pipeline','sklearn_search_adapters','sklearn_search','sklearn']
TESTS=['test_sequential_composition','test_sequential_general','test_sequential_selection','test_pipeline',
       'test_pipeline_selection','test_search','test_sparse_model_selection','test_recursive_selection']
DRIVERS=['reference_sequential_composition_driver','reference_sequential_general_driver','reference_sequential_selection_driver','invalid_input_driver']
GUARDS={'missing_base':'estimator is unallocated','real_nonintegral':'must be integral',
 'nan_no_fit_integer':'class targets must be finite','search_count_zero':'feature count must be positive',
 'search_fraction_invalid':'fraction must lie in (0,1]','search_direction_long':'unknown sequential selection direction',
 'search_unknown_scorer':'unknown sequential selection scorer'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    package_path=PROTOTYPE/'package_report.json';package=json.loads(package_path.read_text())
    assert package['status']=='passed'
    assert all(sha(p)==h for p,h in package['inputs'].items())
    work=Path(package['workspace']);consumer=work/'consumer'
    assert sha(consumer/'app/main.f90')==sha(ROOT/'test/test_sequential_composition.f90')
    assert 'SequentialFeatureSelector composition: PASS'in(PROTOTYPE/'package.log').read_text()
    cache=PROTOTYPE/'reference/report.json';provenance_path=PROTOTYPE/'reference_provenance.json'
    provenance=json.loads(provenance_path.read_text())
    assert sha(cache)==provenance['reference_sha256']
    assert sha(ROOT/'validation/compare_sequential_composition.py')==provenance['generator_sha256']
    assert sha(ROOT/'app/reference_sequential_composition_driver.f90')==provenance['driver_sha256']
    source_manifest=ROOT/'validation/sequential_composition_sources.json'
    sources=json.loads(source_manifest.read_text())['sources'];assert sources==provenance['sources']
    assert all(sha(p)==h for p,h in sources.items())
    old_cache=ROOT/'validation/results/sequential_general/checked/reference_retry/report.json'
    old_provenance=ROOT/'validation/results/sequential_general/cache_provenance.json'
    old=json.loads(old_provenance.read_text())
    assert sha(old_cache)==old['report_sha256']and sha(old['generator'])==old['generator_sha256']
    assert sha(ROOT/'app/reference_sequential_general_driver.f90')==old['driver_source_sha256']
    assert all(sha(p)==h for p,h in old['sources'].items())
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    paths=[ROOT/p for p in tracked if p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
      or p.startswith('validation/')and p.endswith('.py')or p in['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md']]
    paths += [ROOT/p for p in['test/test_sequential_composition.f90','app/reference_sequential_composition_driver.f90',
      'validation/check_sequential_composition.py','validation/compare_sequential_composition.py','validation/sequential_composition_sources.json']]
    paths += [fc,shim,cache,provenance_path,package_path,PROTOTYPE/'package.log',PROTOTYPE/'source_no_fit.json',
      PROTOTYPE/'source_no_fit.py',old_cache,old_provenance,Path(old['generator'])]
    frozen={str(p):sha(p)for p in paths}
    r={'status':'running','workspace':str(work),'package_report':str(package_path),'inputs':frozen,'source_hashes':sources,
       'old_source_hashes':old['sources'],'artifacts':{},'binaries':{},'commands':[],'profiles':{}}
    def save():(OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n')
    def run(command,label):
        r['commands'].append(list(map(str,command)));save()
        with(OUT/(label+'.log')).open('w')as log:
            p=subprocess.run(list(map(str,command)),cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            r.update(status='failed',failure_log=str(OUT/(label+'.log')));save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
    def record(exe):
        r['binaries'][str(exe)]={'sha256':sha(exe),'bytes':exe.stat().st_size};save()
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    deps=work/'formal_deps';deps.mkdir(exist_ok=True)
    archives=list((consumer/'build').rglob('libsequential-composition-consumer.a'));assert len(archives)==1
    for path,name in[(archives[0],'dependency.a'),(shim,'windows_locale_copy.o')]+[(p,p.name)for p in(consumer/'build').rglob('*.mod')]:
        dst=deps/name;shutil.copyfile(path,dst);r['artifacts'][str(dst)]=sha(dst)
    for exe in(consumer/'build').rglob('*.exe'):record(exe)
    sys.path.insert(0,str(ROOT/'validation'))
    from check_invalid_inputs import CASES
    from check_sequential_general import GUARDS as GENERAL_GUARDS
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    for profile in['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);current={'status':'running','tests':[],'guards':[],'references':[]}
        r['profiles'][profile]=current;save()
        flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
        objects=[]
        for name in MODULES:
            obj=folder/(name+'.o')
            run([fc,*flags,*(['-O3']if profile=='optimized'else checked),'-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
            assert sha(folder/(name+'.mod'))==sha(deps/(name+'.mod')),name
            objects.append(obj);r['artifacts'][str(obj)]=sha(obj)
        for name in TESTS+DRIVERS:
            source=ROOT/('test'if name in TESTS else'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            record(exe)
            if name in TESTS:
                run([exe],profile+'_'+name);current['tests'].append({'name':name,'passed':True});save()
        def reject(binary,case,message):
            p=subprocess.run([str(binary),case],env=env,capture_output=True,text=True);text=p.stdout+p.stderr
            assert p.returncode!=0 and'fscikit-learn:'in text and message in text and'Fortran runtime error'not in text and'SIGFPE'not in text,(case,text)
            current['guards'].append({'case':case,'passed':True})
        for case,message in CASES.items():
            if case.startswith('seq_'):reject(folder/'invalid_input_driver.exe',case,message)
        for case,message in GENERAL_GUARDS.items():reject(folder/'test_sequential_general.exe',case,message)
        for case,message in GUARDS.items():reject(folder/'test_sequential_composition.exe',case,message)
        assert len(current['guards'])==37;save()
        for label,script,driver,reference in[
          ('composition','compare_sequential_composition.py','reference_sequential_composition_driver',cache),
          ('general','compare_sequential_general.py','reference_sequential_general_driver',old_cache),
          ('retained','compare_sequential_selection.py','reference_sequential_selection_driver',None)]:
            result_dir=folder/label
            command=[sys.executable,ROOT/'validation'/script,'--executable',folder/(driver+'.exe'),'--results-dir',result_dir]
            if reference:command+=['--reference-cache',reference]
            run(command,profile+'_'+label)
            report=result_dir/('sequential_selection.json'if label=='retained'else'report.json')
            current['references'].append({'name':label,'report':str(report),'sha256':sha(report)});save()
        current['status']='passed';save();print(profile+': configured-selector composition and retained checks PASS',flush=True)
    for key in['inputs','source_hashes','old_source_hashes','artifacts']:
        assert all(sha(p)==h for p,h in r[key].items())
    assert all(sha(p)==v['sha256']for p,v in r['binaries'].items())
    r['status']='passed';r['optimized_scope']=MODULES;save()
    print('All frozen input/dependency/source/binary hashes PASS',flush=True)
if __name__=='__main__':main()
