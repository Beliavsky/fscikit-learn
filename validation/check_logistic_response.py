"""Validate logistic defaults and log probabilities and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from build_logistic_response import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ADDITIONAL=['test_logistic_liblinear','test_logistic_sag','test_logistic_newton_cg','test_logistic_newton_cholesky','test_logistic_cv_dispatch']


def include_baseline_binary(report,work,out):
    """Audit an owned historical executable when this workspace contains one."""
    exe=work/'baseline/reference_logistic_response_driver.exe'
    if not exe.exists():return False
    audit=out/'baseline/input_audit.json'
    assert audit.is_file(),'historical executable has no provenance audit'
    baseline=json.loads(audit.read_text());assert sha(exe)==baseline['executable_sha256']
    report['binaries'][str(exe)]=dict(sha256=baseline['executable_sha256'],bytes=exe.stat().st_size)
    return True

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-logistic-response-')
    archive,=list((work/'consumer/build').rglob('liblogistic-response-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    for name in ADDITIONAL:
        path=ROOT/'test'/(name+'.f90');inputs[str(path)]=sha(path)
    driver=ROOT/'app/reference_logistic_response_driver.f90'
    for p in [Path(__file__),driver,*[ROOT/'app'/(n+'.f90') for n in ['reference_logistic_log_proba_driver','reference_logistic_cv_driver','reference_frozen_driver','reference_frozen_iterative_driver','reference_mutable_search_scoring_driver']],*[ROOT/'validation'/n for n in ['diagnose_logistic_response.py','compare_logistic_cv_lbfgs.py','compare_logistic_log_proba.py','compare_frozen.py','compare_frozen_iterative.py','compare_mutable_search_scoring.py']]]:inputs[str(p)]=sha(p)
    for obj in [IterativeImputer]:
        p=inspect.getsourcefile(obj);inputs[p]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    report['baseline_binary_included']=include_baseline_binary(report,work,OUT)
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    inputs[str(ROOT/'validation/compare_logistic_log_proba.py')]=sha(ROOT/'validation/compare_logistic_log_proba.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_linear_model','sklearn_frozen']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+ADDITIONAL+['reference_logistic_response_driver','reference_logistic_log_proba_driver','reference_logistic_cv_driver','reference_frozen_driver','reference_frozen_iterative_driver','reference_mutable_search_scoring_driver']:
            source=ROOT/('test' if name in TESTS+ADDITIONAL else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS+ADDITIONAL:run([exe],profile+'_'+name);tests.append(name)
        guards={}
        guard_exe=next(Path(p) for p in package['binaries'] if Path(p).name=='test_logistic_defaults.exe') if profile=='checked' else folder/'test_logistic_defaults.exe'
        for mode,message in [('unfitted','not fitted')]:
            proc=subprocess.run([str(guard_exe),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+mode+'.log')).write_text(output)
            assert proc.returncode!=0 and message in output,(mode,output)
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
            guards[mode]=dict(returncode=proc.returncode,diagnostic=message)
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_logistic_log_proba.py','--executable',folder/'reference_logistic_log_proba_driver.exe','--results-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and not result['failures']
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for script,driver in [('compare_mutable_search_scoring','reference_mutable_search_scoring_driver'),('compare_frozen_iterative','reference_frozen_iterative_driver')]:
            destination=OUT/(profile+'_'+script)
            run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--results-dir',destination],profile+'_'+script)
            record=json.loads((destination/'report.json').read_text());assert record['status']=='passed' and not record['failures']
            retained[script]=len(record['cases'])
            for path,h in record['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        for name,extra in [('strict',[]),('defaults',['--defaults'])]:
            destination=OUT/(profile+'_'+name+'_fits')
            run([sys.executable,ROOT/'validation/diagnose_logistic_response.py','--executable',folder/'reference_logistic_response_driver.exe','--results-dir',destination,*extra],profile+'_'+name+'_fits')
            record=json.loads((destination/'report.json').read_text())
            assert record['status']=='diagnosed' and all(c['native_solver']=='lbfgs' and c['fit_matches'] for c in record['cases']),name
            retained[name+'_fits']=len(record['cases'])
            for path,h in record['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        destination=OUT/(profile+'_cv_lbfgs.json')
        run([sys.executable,ROOT/'validation/compare_logistic_cv_lbfgs.py','--executable',folder/'reference_logistic_cv_driver.exe','--report',destination],profile+'_cv_lbfgs')
        record=json.loads(destination.read_text());assert not record['failures']
        retained['cv_lbfgs']=record['configurations']
        destination=OUT/(profile+'_frozen_contracts.json')
        run([sys.executable,ROOT/'validation/compare_frozen.py','--executable',folder/'reference_frozen_driver.exe','--profile',profile,'--report',destination],profile+'_frozen_contracts')
        record=json.loads(destination.read_text());assert all(c['passed'] for c in record['checks'])
        retained['frozen_contracts']=dict(cases=record['cases'],stages=record['stages'],checks=len(record['checks']),rejections=len(record['rejections']),base_endpoint_differences=sum(not c['passed'] for c in record['endpoint_diagnostics']))
        for path,h in record['source_sha256'].items():
            full=str(Path(sklearn.__file__).parent/path);assert sha(full)==h;inputs[full]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites, '+str(len(guards))+' guards and '+str(len(result['cases']))+' logistic defaults and log probabilities configurations PASS',flush=True)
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
