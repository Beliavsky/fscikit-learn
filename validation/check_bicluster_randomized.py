"""Validate randomized spectral biclustering in checked/O3 consumers and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_bicluster_randomized import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bicluster-randomized-')
    archive,=list((work/'consumer/build').rglob('libbicluster-randomized-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_bicluster_randomized_driver','reference_bicluster_driver']
    scripts=['compare_bicluster_randomized','compare_bicluster']
    for p in [Path(sys.executable),Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.cluster._bicluster','sklearn.cluster._kmeans','sklearn.utils.extmath',
                 'sklearn.utils._random','sklearn.utils.sparsefuncs','scipy.linalg._flapack',
                 'scipy.linalg._fblas','numpy._core._multiarray_umath','numpy','sklearn','scipy']:
        import importlib
        p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
    from threadpoolctl import threadpool_info
    for library in threadpool_info():
        p=Path(library['filepath']);inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(command,label):
        with (OUT/(label+'.log')).open('w') as log:
            process=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if process.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            obj=folder/'sklearn_bicluster.o'
            run([FC,*flags,'-O3','-c',ROOT/'src/sklearn_bicluster.f90','-o',obj],profile+'_decomposition')
            assert sha(folder/'sklearn_bicluster.mod')==sha(mods['sklearn_bicluster'])
            objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=list(TESTS) if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+drivers:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        native=folder/'test_bicluster_randomized.exe' if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem=='test_bicluster_randomized')
        guards=dict(method='unsupported spectral bicluster svd_method',oversampling='spectral bicluster n_svd_vecs must be nonnegative',capacity='spectral bicluster SVD sample exceeds native integer capacity')
        for case,message in guards.items():
            proc=subprocess.run([str(native),case],env=env,capture_output=True,text=True)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+case+'.log')).write_text(output)
            assert proc.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
        references={}
        destination=OUT/(profile+'_randomized.json')
        run([sys.executable,ROOT/'validation/compare_bicluster_randomized.py','--executable',folder/'reference_bicluster_randomized_driver.exe','--report',destination],profile+'_randomized')
        result=json.loads(destination.read_text())
        from compare_bicluster_randomized import fixtures
        assert result['status']=='passed' and not result['failures'] and result['configurations']==len(list(fixtures()))
        references['randomized']=dict(configurations=result['configurations'],groups=result['groups'],maximum_absolute_error=result['maximum_absolute_error'],report_sha256=sha(destination))
        retained=OUT/(profile+'_retained');retained.mkdir(exist_ok=True)
        run([sys.executable,ROOT/'validation/compare_bicluster.py','--executable',folder/'reference_bicluster_driver.exe','--results-dir',retained],profile+'_retained')
        destination=retained/'bicluster.json';result=json.loads(destination.read_text())
        configs={(v['seed'],v['case']) for v in result['checks']}
        assert len(configs)==80 and all(v['passed'] for v in result['checks'])
        references['retained']=dict(configurations=80,groups=len(result['checks']),report_sha256=sha(destination))
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references);save()
        print(profile+': '+str(len(tests))+' suites, 3 guards and full raw randomized/retained corpora PASS',flush=True)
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
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error));path.write_text(json.dumps(result,indent=2)+'\n')
        raise
