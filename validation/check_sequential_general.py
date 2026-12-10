"""Validate SequentialFeatureSelector base, scoring, fold and sparse contracts."""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODULES=['sklearn_sequential_selection','sklearn_feature_selection','sklearn']
TESTS=['test_sequential_general','test_sequential_selection','test_recursive_selection','test_selection',
       'test_pipeline_selection','test_sparse_model_selection','test_self_training_sparse','test_pipeline']
DRIVERS=['reference_sequential_general_driver','reference_sequential_selection_driver','invalid_input_driver']
GUARDS={'unfitted':'not fitted','fraction_zero':'fraction must lie in (0,1]',
 'fraction_large':'fraction must lie in (0,1]','fraction_nan':'fraction must be finite',
 'plan_empty':'CV plan is empty','plan_index':'CV index out of range','plan_unallocated':'CV indices unallocated',
 'plan_empty_train':'CV fold is empty','unknown_scorer':'unknown sequential selection scorer',
 'sparse_dense_base':'unsupported SequentialFeatureSelector base/storage'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=ROOT/'validation/results/sequential_general_formal';out.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='fsklearn-sequential-general-'))
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
    shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    tracked=subprocess.run(['git','ls-files'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    paths=[ROOT/p for p in tracked if p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
        or p.startswith('validation/') and p.endswith('.py') or p in ['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md']]
    paths += [ROOT/p for p in ['test/test_sequential_general.f90','app/reference_sequential_general_driver.f90',
        'validation/compare_sequential_general.py','validation/check_sequential_general.py','validation/sequential_general_sources.json']]
    paths += [fc,fpm,shim]
    cache=ROOT/'validation/results/sequential_general/checked/reference_retry/report.json'
    provenance_path=ROOT/'validation/results/sequential_general/cache_provenance.json'
    provenance=json.loads(provenance_path.read_text())
    positive_ridge=ROOT/'validation/results/sequential_general/positive_sparse_ridge.json'
    paths += [cache,provenance_path,Path(provenance['generator']),positive_ridge]
    assert provenance['status']=='passed'and sha(cache)==provenance['report_sha256']
    assert sha(provenance['generator'])==provenance['generator_sha256']
    assert sha(ROOT/'app/reference_sequential_general_driver.f90')==provenance['driver_source_sha256']
    # The original implementation hash is provenance, not an oracle key:
    # regression checks must also accept later native implementations.
    assert json.loads(positive_ridge.read_text())['status']=='passed'
    frozen={str(p):sha(p)for p in paths}
    manifest=json.loads((ROOT/'validation/sequential_general_sources.json').read_text())
    assert manifest['sources']==provenance['sources']
    for p,h in manifest['sources'].items():assert sha(p)==h,p
    result={'status':'running','workspace':str(work),'inputs':frozen,'source_hashes':manifest['sources'],
            'commands':[],'artifacts':{},'binaries':{},'profiles':{}}
    def save():(out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    def run(command,log,cwd=None):
        result['commands'].append([str(x)for x in command]);save()
        with log.open('w')as f:
            p=subprocess.run([str(x)for x in command],cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            result['status']='failed';result['failure_log']=str(log);save()
            raise RuntimeError(str(log)+'\n'+log.read_text(errors='replace')[-2500:])
        return p
    def record(exe):
        result['binaries'][str(exe)]={'sha256':sha(exe),'bytes':exe.stat().st_size};save()
    save();consumer=work/'consumer';(consumer/'app').mkdir(parents=True)
    (consumer/'app/main.f90').write_bytes((ROOT/'test/test_sequential_general.f90').read_bytes())
    (consumer/'fpm.toml').write_text('name="sequential-general-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    run([fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror',
         '--flag','-ffree-line-length-none '+' '.join(checked),'--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug',
         '--jobs','4'],out/'package.log',consumer)
    assert 'general SequentialFeatureSelector: PASS'in(out/'package.log').read_text()
    deps=work/'deps';deps.mkdir()
    archives=list((consumer/'build').rglob('libsequential-general-consumer.a'));assert len(archives)==1
    for src,name in [(archives[0],'dependency.a'),(shim,'windows_locale_copy.o')]+[(p,p.name)for p in(consumer/'build').rglob('*.mod')]:
        dst=deps/name;shutil.copy2(src,dst);result['artifacts'][str(dst)]=sha(dst)
    for exe in(consumer/'build').rglob('*.exe'):record(exe)
    print('fresh fpm public consumer: PASS',flush=True)
    sys.path.insert(0,str(ROOT/'validation'))
    from check_invalid_inputs import CASES
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir();current={'tests':[],'references':[],'guards':[]};result['profiles'][profile]=current;save()
        flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form',
               '-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
        numeric=['-O3']if profile=='optimized'else checked;objects=[]
        for name in MODULES:
            obj=folder/(name+'.o');run([fc,*flags,*numeric,'-c',ROOT/'src'/(name+'.f90'),'-o',obj],out/(profile+'_'+name+'.log'))
            assert sha(folder/(name+'.mod'))==sha(deps/(name+'.mod')),name
            objects.append(obj);result['artifacts'][str(obj)]=sha(obj)
        for name in TESTS+DRIVERS:
            src=ROOT/('test'if name in TESTS else'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([fc,*flags,*checked,src,*objects,deps/'dependency.a',shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],out/(profile+'_'+name+'_build.log'))
            record(exe)
            if name in TESTS:
                log=out/(profile+'_'+name+'.log');run([exe],log);current['tests'].append({'name':name,'passed':True,'log':str(log)});save()
        def reject(exe,case,expected):
            p=subprocess.run([str(exe),case],capture_output=True,text=True,env=env)
            output=p.stdout+p.stderr
            assert p.returncode!=0 and'fscikit-learn:'in output and expected in output and'SIGFPE'not in output and'Fortran runtime error'not in output,(case,output)
            current['guards'].append({'case':case,'passed':True})
        for case,expected in CASES.items():
            if case.startswith('seq_'):reject(folder/'invalid_input_driver.exe',case,expected)
        for case,expected in GUARDS.items():reject(folder/'test_sequential_general.exe',case,expected)
        for label,command,report in [
          ('general',[sys.executable,ROOT/'validation/compare_sequential_general.py','--executable',folder/'reference_sequential_general_driver.exe','--results-dir',folder/'general','--reference-cache',cache],folder/'general/report.json'),
          ('retained',[sys.executable,ROOT/'validation/compare_sequential_selection.py','--executable',folder/'reference_sequential_selection_driver.exe','--results-dir',folder/'retained'],folder/'retained/sequential_selection.json')]:
            run(command,out/(profile+'_'+label+'.log'))
            if label=='general':
                replay=json.loads(report.read_text())
                assert replay['source_calls']==0 and replay['reference_cache_hits']==954
                assert len(replay['matching_rejections'])==132 and not replay['failures']
            current['references'].append({'name':label,'report':str(report),'sha256':sha(report)});save()
        current['status']='passed';print(profile+': native and reference checks PASS',flush=True);save()
    for key in ['inputs','source_hashes','artifacts']:
        assert all(sha(p)==h for p,h in result[key].items())
    assert all(sha(p)==r['sha256']for p,r in result['binaries'].items())
    for current in result['profiles'].values():
        assert all(sha(r['report'])==r['sha256']for r in current['references'])
    result['status']='passed';result['optimized_scope']=MODULES;save()
    print('all source, dependency, binary and reference hashes verified',flush=True)
if __name__=='__main__':main()
