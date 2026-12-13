"""Validate stateful and recursive sequential selection and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from build_sequential_stateful import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-sequential-stateful-')
    archive,=list((work/'consumer/build').rglob('libsequential-stateful-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_sequential_stateful_driver.f90'
    for p in [Path(__file__),driver,*[ROOT/'app'/(n+'.f90') for n in ['reference_sequential_composed_base_driver','reference_sequential_unsupervised_driver']],*[ROOT/'validation'/n for n in ['compare_sequential_composed_base.py','compare_sequential_unsupervised.py']]]:inputs[str(p)]=sha(p)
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
    inputs[str(ROOT/'validation/compare_sequential_stateful.py')]=sha(ROOT/'validation/compare_sequential_stateful.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_transformer_protocol','sklearn_feature_composition','sklearn_sequential_unsupervised','sklearn_sequential_selection','sklearn_frozen','sklearn_pipeline']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_sequential_stateful_driver','reference_sequential_composed_base_driver','reference_sequential_unsupervised_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards={}
        guard_exe=next(Path(p) for p in package['binaries'] if Path(p).name=='test_sequential_matrix.exe') if profile=='checked' else folder/'test_sequential_matrix.exe'
        for mode,message in [('shape','X and y sample counts differ'),('empty_outputs','must have outputs'),('fractional','must be integral'),('scorer','unknown sequential selection scorer')]:
            proc=subprocess.run([str(guard_exe),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+mode+'.log')).write_text(output)
            assert proc.returncode!=0 and message in output,(mode,output)
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
            guards[mode]=dict(returncode=proc.returncode,diagnostic=message)
        nested_exe=next(Path(p) for p in package['binaries'] if Path(p).name=='test_sequential_stateful.exe') if profile=='checked' else folder/'test_sequential_stateful.exe'
        run([nested_exe,'nested'],profile+'_nested_selector')
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_sequential_stateful.py','--executable',folder/'reference_sequential_stateful_driver.exe','--results-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and not result['failures']
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for script,driver in [('compare_sequential_composed_base','reference_sequential_composed_base_driver'),('compare_sequential_unsupervised','reference_sequential_unsupervised_driver')]:
            destination=OUT/(profile+'_'+script)
            command=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--results-dir',destination]
            if script=='compare_sequential_unsupervised':
                cache=ROOT/'validation/results/sequential_unsupervised/checked_unsupervised/report.json'
                if cache.exists():
                    inputs[str(cache)]=sha(cache);command+=['--reference-cache',cache]
            run(command,profile+'_'+script)
            record=json.loads((destination/'report.json').read_text());assert record['status']=='passed' and not record['failures']
            retained[script]=len(record['cases'])
            for path,h in record['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites, '+str(len(guards))+' guards and '+str(len(result['cases']))+' stateful and recursive sequential selection configurations PASS',flush=True)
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
