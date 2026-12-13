"""Validate recursive selector missing values and remove owned builds."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from build_frozen_supervised_scores import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-frozen-supervised-scores-')
    archive,=list((work/'consumer/build').rglob('libfrozen-supervised-scores-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_frozen_supervised_scores_driver.f90'
    for p in [Path(__file__),driver,ROOT/'app/reference_frozen_ensemble_selection_driver.f90',ROOT/'validation/compare_frozen_ensemble_selection.py',ROOT/'app/reference_frozen_predictor_mutable_driver.f90',ROOT/'validation/compare_frozen_predictor_mutable.py']:inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    inputs[str(ROOT/'validation/compare_frozen_supervised_scores.py')]=sha(ROOT/'validation/compare_frozen_supervised_scores.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            flags.append('-O3')
            for name in ['sklearn_transformer_protocol','sklearn_frozen','sklearn_pipeline']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_frozen_supervised_scores_driver','reference_frozen_ensemble_selection_driver','reference_frozen_predictor_mutable_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        test_exe=next((work/'consumer/build').rglob('test_frozen_supervised_scores.exe')) if profile=='checked' else folder/'test_frozen_supervised_scores.exe'
        run([test_exe,'class'],profile+'_class_matrix')
        guards={}
        for mode,diagnostic in dict(multiclass='subset metrics reject multioutput targets',continuous='integral classification targets',length='invalid label sizes',weights='sample weight length mismatch',center='cannot center sparse matrices').items():
            proc=subprocess.run([str(test_exe),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+mode+'.log')).write_text(output)
            assert proc.returncode!=0 and diagnostic in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
            guards[mode]=dict(returncode=proc.returncode,diagnostic=diagnostic)
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_frozen_supervised_scores.py','--driver',folder/'reference_frozen_supervised_scores_driver.exe','--output-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and set(result['source_guards'])==set(guards)
        for path,h in result['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        destination=OUT/(profile+'_ensembles')
        run([sys.executable,ROOT/'validation/compare_frozen_ensemble_selection.py','--driver',folder/'reference_frozen_ensemble_selection_driver.exe','--output-dir',destination],profile+'_ensembles')
        record=json.loads((destination/'report.json').read_text());assert record['status']=='passed'
        retained['ensembles']=record['case_count']
        for path,h in record['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        destination=OUT/(profile+'_mutable')
        run([sys.executable,ROOT/'validation/compare_frozen_predictor_mutable.py','--executable',folder/'reference_frozen_predictor_mutable_driver.exe','--results-dir',destination],profile+'_mutable')
        record=json.loads((destination/'report.json').read_text());assert record['status']=='passed' and not record['failures']
        retained['mutable']=len(record['cases'])
        for path,h in record['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites, '+str(len(guards))+' guards and '+str(len(result['cases']))+' frozen supervised score configurations PASS',flush=True)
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
