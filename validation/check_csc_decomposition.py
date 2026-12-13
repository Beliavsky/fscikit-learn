"""Validate CSC decomposition in checked/O3 consumers and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_csc_decomposition import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-csc-decomposition-')
    archive,=list((work/'consumer/build').rglob('libcsc-decomposition-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_csc_decomposition_driver','reference_pca_sparse_driver','reference_truncated_arpack_driver']
    scripts=['compare_csc_decomposition','compare_pca_sparse','compare_truncated_arpack']
    for p in [Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.decomposition._pca','sklearn.decomposition._base','sklearn.decomposition._truncated_svd',
                 'sklearn.utils.sparsefuncs','sklearn.utils.sparsefuncs_fast','sklearn.utils._arpack',
                 'scipy.sparse.linalg._eigen._svds','scipy.sparse.linalg._eigen.arpack._arpack',
                 'scipy.linalg._flapack','numpy','sklearn','scipy']:
        import importlib
        p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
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
            obj=folder/'sklearn_decomposition.o'
            run([FC,*flags,'-O3','-c',ROOT/'src/sklearn_decomposition.f90','-o',obj],profile+'_decomposition')
            assert sha(folder/'sklearn_decomposition.mod')==sha(mods['sklearn_decomposition'])
            objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=list(TESTS) if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+drivers:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        native=folder/'test_csc_decomposition.exe' if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem=='test_csc_decomposition')
        guards=dict(nan='CSC decomposition data must be finite',tail='CSC decomposition data must be finite',svd_tail='CSC decomposition data must be finite',solver='PCA sparse input requires auto, arpack or covariance_eigh',width='PCA sparse query shape mismatch',unfitted='truncated_svd is not fitted',pointer='compressed sparse pointers are out of bounds')
        for case,message in guards.items():
            proc=subprocess.run([str(native),case],env=env,capture_output=True,text=True)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+case+'.log')).write_text(output)
            assert proc.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
        references={}
        for script,driver in zip(scripts,drivers):
            destination=OUT/(profile+'_'+script+'.json')
            cmd=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--report',destination]
            # Existing retained corpus identifies Source's undefined zero-variance ratios.
            if script=='compare_truncated_arpack':cmd.append('--allow-undefined-ratios')
            run(cmd,profile+'_'+script)
            result=json.loads(destination.read_text());assert not result.get('failures')
            references[script]=dict(configurations=result['configurations'],report_sha256=sha(destination))
            if script=='compare_csc_decomposition':
                assert result['status']=='passed'
                references[script].update(accepted=result['accepted'],rejected=result['rejected'],maximum_absolute_error=result['maximum_absolute_error'])
            else:
                references[script]['numerical_certificates']=result.get('numerical_certificates',0)
                for p,h in result['inputs_sha256'].items():
                    assert sha(p)==h;inputs[p]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references);save()
        print(profile+': '+str(len(tests))+' suites, 7 guards and full raw reference corpora PASS',flush=True)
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
