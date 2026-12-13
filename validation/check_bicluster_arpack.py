"""Validate ARPACK spectral biclustering in checked/O3 consumers and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_bicluster_arpack import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bicluster-arpack-')
    archive,=list((work/'consumer/build').rglob('libbicluster-arpack-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_bicluster_arpack_driver','reference_bicluster_randomized_driver','reference_bicluster_driver','reference_pca_sparse_driver','reference_truncated_arpack_driver','reference_kernel_arpack_driver']
    scripts=['compare_bicluster_arpack','compare_bicluster_randomized','compare_bicluster','compare_pca_sparse','compare_truncated_arpack','compare_kernel_arpack']
    for p in [Path(sys.executable),Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.cluster._bicluster','sklearn.cluster._kmeans','sklearn.utils.extmath',
                 'sklearn.utils._random','sklearn.utils.sparsefuncs','scipy.sparse.linalg._eigen._svds','scipy.sparse.linalg._eigen.arpack._arpack','scipy.linalg._flapack',
                 'scipy.linalg._fblas','numpy._core._multiarray_umath','numpy','sklearn','scipy']:
        import importlib
        p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
    from threadpoolctl import threadpool_info
    for library in threadpool_info():
        p=Path(library['filepath']);inputs[str(p)]=sha(p)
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
            for name in ['sklearn_arpack','sklearn_bicluster']:
                obj=folder/(name+'.o')
                run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name])
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=list(TESTS) if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+drivers:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        native=folder/'test_bicluster_arpack.exe' if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem=='test_bicluster_arpack')
        guards=dict(ncv_zero='spectral bicluster ARPACK requires rank < n_svd_vecs',ncv_rank='spectral bicluster ARPACK requires rank < n_svd_vecs',ncv_dim='spectral bicluster ARPACK requires rank < n_svd_vecs',rank='spectral bicluster ARPACK requires rank < min(shape)')
        for case,message in guards.items():
            proc=subprocess.run([str(native),case],env=env,capture_output=True,text=True)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+case+'.log')).write_text(output)
            assert proc.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
        references={}
        for name in ['arpack','randomized']:
            destination=OUT/(profile+'_'+name+'.json')
            run([sys.executable,ROOT/'validation'/('compare_bicluster_'+name+'.py'),'--executable',folder/('reference_bicluster_'+name+'_driver.exe'),'--report',destination],profile+'_'+name)
            result=json.loads(destination.read_text())
            from compare_bicluster_arpack import fixtures as arpack_cases
            from compare_bicluster_randomized import fixtures as randomized_cases
            count=len(list(arpack_cases() if name=='arpack' else randomized_cases()))
            expected_status='validated_with_degenerate_partition_certificates' if name=='arpack' else 'passed'
            assert result['status']==expected_status and not result['failures'] and result['configurations']==count
            references[name]=dict(configurations=count,groups=result['groups'],maximum_absolute_error=result['maximum_absolute_error'],report_sha256=sha(destination))
            if name=='arpack':
                assert len(result['certificates'])==144
                assert all(v['config']['kind']==0 and v['config']['kr']==2 and v['getters_consistent'] for v in result['certificates'])
                references[name].update(degenerate_partition_certificates=len(result['certificates']),strict_partition_differences=len(result['strict_failures']))
        retained=OUT/(profile+'_retained');retained.mkdir(exist_ok=True)
        run([sys.executable,ROOT/'validation/compare_bicluster.py','--executable',folder/'reference_bicluster_driver.exe','--results-dir',retained],profile+'_retained')
        destination=retained/'bicluster.json';result=json.loads(destination.read_text())
        configs={(v['seed'],v['case']) for v in result['checks']}
        assert len(configs)==80 and all(v['passed'] for v in result['checks'])
        references['retained']=dict(configurations=80,groups=len(result['checks']),report_sha256=sha(destination))
        for name in ['pca_sparse','truncated_arpack','kernel_arpack']:
            destination=OUT/(profile+'_'+name+'.json')
            command=[sys.executable,ROOT/'validation'/('compare_'+name+'.py'),'--executable',folder/('reference_'+name+'_driver.exe'),'--report',destination]
            if name=='truncated_arpack':command.append('--allow-undefined-ratios')
            run(command,profile+'_'+name)
            result=json.loads(destination.read_text());assert not result['failures']
            module=__import__('compare_'+name);count=len(list(module.fixtures()))
            assert result['configurations']==count
            references[name]=dict(configurations=count,numerical_certificates=result.get('numerical_certificates',0),report_sha256=sha(destination))
            for p,h in result['inputs_sha256'].items():
                assert sha(p)==h
                if Path(p).is_relative_to(work):
                    assert p in report['binaries'] and report['binaries'][p]['sha256']==h
                    report['binary_inputs'][p]=h
                else:inputs[p]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references);save()
        print(profile+': '+str(len(tests))+' suites, 4 guards and full corpora validated; constant-embedding partition differences remain explicit',flush=True)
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
    report.update(status='validated_with_degenerate_partition_certificates',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        path=OUT/'report.json'
        if path.exists():
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error));path.write_text(json.dumps(result,indent=2)+'\n')
        raise
