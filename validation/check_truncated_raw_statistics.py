"""Validate randomized SVD raw statistics in checked/O3 consumers and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_truncated_raw_statistics import ROOT,OUT,FC,TESTS
from compare_truncated_raw_statistics import fixtures as raw_fixtures
from compare_pca_sparse import fixtures as pca_fixtures
from compare_truncated_arpack import fixtures as arpack_fixtures
from compare_csc_decomposition import cases as csc_fixtures
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-truncated-raw-statistics-')
    archive,=list((work/'consumer/build').rglob('libtruncated-raw-statistics-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_truncated_raw_statistics_driver','reference_truncated_sparse_driver','reference_pca_sparse_driver','reference_truncated_arpack_driver','reference_csc_decomposition_driver']
    scripts=['compare_truncated_raw_statistics','compare_truncated_sparse','compare_pca_sparse','compare_truncated_arpack','compare_csc_decomposition']
    for p in [ROOT/'validation/compare_gp_kernels.py',ROOT/'validation/compare_function_transformer.py',Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.decomposition._pca','sklearn.decomposition._base','sklearn.decomposition._truncated_svd',
                 'sklearn.utils.sparsefuncs','sklearn.utils.sparsefuncs_fast','sklearn.utils.extmath','sklearn.utils._arpack',
                 'scipy.sparse.linalg._eigen._svds','scipy.sparse.linalg._eigen.arpack._arpack',
                 'scipy.linalg._flapack','scipy.linalg._fblas','numpy._core._multiarray_umath','numpy','sklearn','scipy']:
        import importlib
        p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),inputs=inputs,binary_inputs={},profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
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
        if profile=='checked':
            baseline=work/'previous';baseline.mkdir(exist_ok=True)
            previous=baseline/'sklearn_decomposition.f90'
            previous.write_bytes(subprocess.check_output(['git','show','9829de99:src/sklearn_decomposition.f90'],cwd=ROOT))
            (OUT/'sklearn_decomposition_before.f90').write_bytes(previous.read_bytes())
            obj=baseline/'sklearn_decomposition.o';exe=baseline/'previous.exe'
            oldflags=['-I'+str(baseline),'-J'+str(baseline),*[f for f in flags if not f.startswith('-J')]]
            run([FC,*oldflags,'-c',previous,'-o',obj],'previous_module_build')
            run([FC,*oldflags,ROOT/'app/reference_truncated_raw_statistics_driver.f90',obj,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],'previous_driver_build')
            report['artifacts'][str(obj)]=sha(obj);report['artifacts'][str(previous)]=sha(previous)
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            run([sys.executable,ROOT/'validation/compare_truncated_raw_statistics.py','--executable',exe,'--report',OUT/'previous_module_gate.json','--baseline'],'previous_module_gate')
            gate=json.loads((OUT/'previous_module_gate.json').read_text())
            assert gate['status']=='expected_previous_failure' and len(gate['failures'])==2
            report['previous_module_gate']=dict(configurations=2,ratio_failures=2,report_sha256=sha(OUT/'previous_module_gate.json'))
        references={}
        for script,driver in zip(scripts,drivers):
            destination=OUT/(profile+'_'+script+'.json')
            cmd=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--report',destination]
            if script=='compare_truncated_arpack':cmd.append('--allow-undefined-ratios')
            if script=='compare_truncated_sparse':cmd+=['--profile','checked' if profile=='checked' else 'release']
            run(cmd,profile+'_'+script)
            result=json.loads(destination.read_text());assert not result.get('failures')
            count=result.get('configurations',result.get('fixtures'))
            expected=dict(compare_truncated_raw_statistics=len(list(raw_fixtures())),compare_truncated_sparse=680,compare_pca_sparse=len(list(pca_fixtures())),compare_truncated_arpack=len(list(arpack_fixtures())),compare_csc_decomposition=len(list(csc_fixtures())))
            assert count==expected[script],(script,count)
            references[script]=dict(configurations=count,report_sha256=sha(destination))
            if script in ['compare_csc_decomposition','compare_truncated_raw_statistics']:
                assert result['status']=='passed'
                references[script]['maximum_absolute_error']=result['maximum_absolute_error']
            if script=='compare_truncated_sparse':
                assert result['native_sha256']==sha(folder/(driver+'.exe'))
                invalid=json.loads(destination.with_name(destination.stem+'_invalid.json').read_text())
                assert len(invalid['checks'])==19 and all(v['passed'] for v in invalid['checks'])
                references[script].update(rejections=19,undefined_ratio_certificates=len(result['undefined_ratio_certificates']),basis_certificates=len(result['basis_certificates']),source_parameter_bugs=len(result['source_parameter_bugs']))
            else:
                references[script]['numerical_certificates']=result.get('numerical_certificates',0)
            for p,h in result.get('inputs_sha256',{}).items():
                assert sha(p)==h
                if Path(p).is_relative_to(work):
                    assert p in report['binaries'] and report['binaries'][p]['sha256']==h
                    report['binary_inputs'][p]=h
                else:inputs[p]=h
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
