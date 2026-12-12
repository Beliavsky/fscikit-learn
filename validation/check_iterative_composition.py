"""Validate iterative compositions and mutable evaluation and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from build_iterative_composition import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-iterative-composition-')
    archive,=list((work/'consumer/build').rglob('libiterative-composition-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_iterative_composition_driver.f90'
    for p in [Path(__file__),driver,*[ROOT/'app'/(n+'.f90') for n in ['reference_iterative_impute_driver','reference_iterative_estimators_driver','reference_iterative_search_driver']],*[ROOT/'validation'/n for n in ['compare_iterative_impute.py','compare_iterative_estimators.py','compare_iterative_search.py']]]:inputs[str(p)]=sha(p)
    for obj in [IterativeImputer]:
        p=inspect.getsourcefile(obj);inputs[p]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    inputs[str(ROOT/'validation/compare_iterative_composition.py')]=sha(ROOT/'validation/compare_iterative_composition.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_transformer_protocol','sklearn_iterative_composition','sklearn_feature_composition','sklearn_pipeline','sklearn_search']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_iterative_composition_driver','reference_iterative_impute_driver','reference_iterative_estimators_driver','reference_iterative_search_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards=dict(sparse='IterativeImputer requires dense input',weights='Pipeline final transformer has no native fit weights',readonly='posterior IterativeImputer requires mutable composition evaluation')
        if profile=='optimized':
            for case,message in guards.items():
                result=subprocess.run([str(folder/'test_iterative_composition.exe'),case],env=env,capture_output=True,text=True)
                output=result.stdout+result.stderr;(OUT/(profile+'_'+case+'.log')).write_text(output)
                assert result.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_iterative_composition.py','--executable',folder/'reference_iterative_composition_driver.exe','--results-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and not result['failures']
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for script,driver in [('compare_iterative_impute','reference_iterative_impute_driver')]:
            destination=OUT/(profile+'_'+script+'.json')
            legacy_profile='checked' if profile=='checked' else 'release'
            run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--report',destination,'--profile',legacy_profile],profile+'_'+script)
            record=json.loads(destination.read_text());retained[script]=dict(checks=len(record['checks']),fixtures=record['fixtures'],conditional_covariance_replays=len(record['conditional_covariance_replays']))
        destination=OUT/(profile+'_custom_estimators')
        run([sys.executable,ROOT/'validation/compare_iterative_estimators.py','--executable',folder/'reference_iterative_estimators_driver.exe','--results-dir',destination],profile+'_custom_estimators')
        custom=json.loads((destination/'report.json').read_text());assert custom['status']=='passed' and not custom['failures']
        retained['custom_estimators']=len(custom['cases'])
        for path,h in custom['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        destination=OUT/(profile+'_parameter_search')
        run([sys.executable,ROOT/'validation/compare_iterative_search.py','--executable',folder/'reference_iterative_search_driver.exe','--results-dir',destination],profile+'_parameter_search')
        prior=json.loads((destination/'report.json').read_text());assert prior['status']=='passed' and not prior['failures']
        retained['parameter_search']=len(prior['cases'])
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites, 3 guards and '+str(len(result['cases']))+' iterative composition configurations PASS',flush=True)
    assert all(sha(p)==h for p,h in inputs.items())
    assert all(sha(p)==h for p,h in report['artifacts'].items())
    assert all(sha(p)==v['sha256'] for p,v in report['binaries'].items())
    evidence=[p for p in OUT.rglob('*') if p.is_file() and p!=OUT/'report.json']
    report['evidence']={str(p):sha(p) for p in evidence};save()
    for p in [work,*work.parents,*work.rglob('*')]:assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,str(p)
    removed=sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    literal=str(work).replace("'","''")
    subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"],check=True)
    assert not work.exists() and all(sha(p)==h for p,h in report['evidence'].items())
    report.update(status='passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        path=OUT/'report.json'
        if path.exists():
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error))
            path.write_text(json.dumps(result,indent=2)+'\n')
        raise
