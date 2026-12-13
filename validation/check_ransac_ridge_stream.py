"""Validate RANSAC shared Ridge streams and remove owned builds."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from build_ransac_ridge_stream import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ransac-ridge-stream-')
    archive,=list((work/'consumer/build').rglob('libransac-ridge-stream-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_ransac_ridge_stream_driver.f90'
    for p in [Path(__file__),driver,ROOT/'app/reference_ransac_ridge_stream_guards.f90',ROOT/'app/reference_ransac_bases_driver.f90',ROOT/'validation/compare_ransac_bases.py',ROOT/'validation/compare_ransac_controls.py',ROOT/'app/reference_ridge_shared_rng_driver.f90',ROOT/'app/reference_ridge_stochastic_driver.f90',ROOT/'app/reference_ridge_solver_driver.f90',ROOT/'validation/compare_ridge_stochastic.py',ROOT/'validation/compare_ridge_solver.py']:inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',TEMP=str(work),TMP=str(work))
    inputs[str(ROOT/'validation/compare_ransac_ridge_stream.py')]=sha(ROOT/'validation/compare_ransac_ridge_stream.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            flags.append('-O3')
            for name in ['sklearn_ridge_solver','sklearn_ridge_estimator_core','sklearn_linear_model']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_ransac_ridge_stream_driver','reference_ransac_bases_driver','reference_ransac_ridge_stream_guards','reference_ridge_shared_rng_driver','reference_ridge_stochastic_driver','reference_ridge_solver_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards={}
        modes=[(kind,mode) for kind in range(2) for mode in ['missing_min','solver','weight_length','query_width','query_nan_tail']]
        for kind,mode in modes:
            name=str(kind)+'_'+mode
            proc=subprocess.run([str(folder/'reference_ransac_ridge_stream_guards.exe'),str(kind),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+name+'.log')).write_text(output)
            assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
            guards[name]=proc.returncode
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_ransac_ridge_stream.py','--driver',folder/'reference_ransac_ridge_stream_driver.exe','--output-dir',reference,'--raw-driver',folder/'reference_ridge_shared_rng_driver.exe'],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and set(result['source_guards'])==set(guards)
        for path,h in result['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for category,script,exe in [('ridge_stochastic','compare_ridge_stochastic.py','reference_ridge_stochastic_driver.exe'),('ridge_solver','compare_ridge_solver.py','reference_ridge_solver_driver.exe')]:
            destination=OUT/(profile+'_'+category+'.json')
            run([sys.executable,ROOT/'validation'/script,'--executable',folder/exe,'--report',destination],profile+'_'+category)
            record=json.loads(destination.read_text());retained[category]=record.get('configurations',record.get('cases'))
            assert sha(ROOT/'src/sklearn_ridge_solver.f90')==record['source_sha256']
            assert sha(ROOT/'validation'/script)==record['validator_sha256']
            for path,h in record.get('reference_sha256',{}).items():
                source=Path(sklearn.__file__).parent/path;assert sha(source)==h;inputs[str(source)]=h
        destination=OUT/(profile+'_ransac_bases')
        run([sys.executable,ROOT/'validation/compare_ransac_bases.py','--driver',folder/'reference_ransac_bases_driver.exe','--output-dir',destination],profile+'_ransac_bases')
        record=json.loads((destination/'report.json').read_text());assert record['status']=='passed' and record['case_count']==522
        retained['ransac_bases']=record['case_count']
        for path,h in record['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        report['profiles'][profile]=dict(tests=tests,guards=guards,reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),raw_cases=len(result['raw_cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites and '+str(len(result['cases']))+' direct RANSAC base cases PASS',flush=True)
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
