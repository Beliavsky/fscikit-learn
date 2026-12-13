"""Validate fixed spectral centroid initialization and clean the owned build."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_bicluster_initial_centers import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bicluster-initial-centers-')
    archive,=list((work/'consumer/build').rglob('libbicluster-initial-centers-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_bicluster_initial_centers_driver','reference_bicluster_sparse_driver','reference_bicluster_sparse_peak','reference_bicluster_arpack_driver','reference_bicluster_randomized_driver','reference_bicluster_driver']
    scripts=['compare_bicluster_initial_centers','compare_bicluster_sparse','compare_bicluster_arpack','compare_bicluster_randomized','compare_bicluster','check_bicluster_sparse_memory']
    for p in [Path(sys.executable),Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.cluster._bicluster','sklearn.cluster._kmeans','sklearn.utils.extmath',
                 'sklearn.utils._random','sklearn.utils.sparsefuncs','scipy.sparse.linalg._eigen._svds','scipy.sparse.linalg._eigen.arpack._arpack','scipy.linalg._flapack',
                 'scipy.linalg._fblas','numpy._core._multiarray_umath','numpy','sklearn','scipy',
                 'sklearn.utils.validation','scipy.sparse._compressed','scipy.sparse._data',
                 'scipy.sparse._sparsetools','scipy.sparse._csr','scipy.sparse._csc']:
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
            for name in ['sklearn_bicluster']:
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
        native=folder/'test_bicluster_initial_centers.exe' if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem=='test_bicluster_initial_centers')
        guards=dict(shape='KMeans initial center shape mismatch',nan='X contains NaN or infinity',projection='KMeans initial center shape mismatch',pair='KMeans initial center shape mismatch',mini_shape='MiniBatchKMeans initial center shape mismatch')
        for case,message in guards.items():
            proc=subprocess.run([str(native),case],env=env,capture_output=True,text=True)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+case+'.log')).write_text(output)
            assert proc.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
        references={}
        for name in ['initial_centers','sparse','arpack','randomized']:
            destination=OUT/(profile+'_'+name+'.json')
            run([sys.executable,ROOT/'validation'/('compare_bicluster_'+name+'.py'),'--executable',folder/('reference_bicluster_'+name+'_driver.exe'),'--report',destination],profile+'_'+name)
            result=json.loads(destination.read_text())
            from compare_bicluster_initial_centers import fixtures as initial_cases
            from compare_bicluster_sparse import fixtures as sparse_cases
            from compare_bicluster_arpack import fixtures as arpack_cases
            from compare_bicluster_randomized import fixtures as randomized_cases
            count=len(list(initial_cases() if name=='initial_centers' else sparse_cases() if name=='sparse' else arpack_cases() if name=='arpack' else randomized_cases()))
            expected_status='validated_with_svd_basis_certificates' if name=='initial_centers' else 'validated_with_degenerate_partition_certificates' if name in ['sparse','arpack'] else 'passed'
            assert result['status']==expected_status and not result['failures'] and result['configurations']==count
            references[name]=dict(configurations=count,groups=result['groups'],maximum_absolute_error=result['maximum_absolute_error'],report_sha256=sha(destination))
            if name in ['initial_centers','sparse','arpack']:
                if name=='arpack':assert len(result['certificates'])==144
                if name!='initial_centers':assert all(v['config']['kind']==0 and v['config']['kr']==2 and v['getters_consistent'] for v in result['certificates'])
                else:
                    assert all(v['kind'] in ['constant_scaled_perron_embedding','svd_sign_basis_replay'] for v in result['certificates'])
                    assert all(not v.get('replay_failures',[]) for v in result['certificates'])
                references[name].update(degenerate_partition_certificates=sum(v['kind']=='constant_scaled_perron_embedding' for v in result['certificates']),svd_basis_replay_certificates=sum(v['kind']=='svd_sign_basis_replay' for v in result['certificates']),strict_partition_differences=len(result['strict_failures']),rejections=len(result.get('rejections',[])))
        retained=OUT/(profile+'_retained');retained.mkdir(exist_ok=True)
        run([sys.executable,ROOT/'validation/compare_bicluster.py','--executable',folder/'reference_bicluster_driver.exe','--results-dir',retained],profile+'_retained')
        destination=retained/'bicluster.json';result=json.loads(destination.read_text())
        configs={(v['seed'],v['case']) for v in result['checks']}
        assert len(configs)==80 and all(v['passed'] for v in result['checks'])
        references['retained']=dict(configurations=80,groups=len(result['checks']),report_sha256=sha(destination))
        destination=OUT/(profile+'_memory.json')
        run([sys.executable,ROOT/'validation/check_bicluster_sparse_memory.py','--executable',folder/'reference_bicluster_sparse_peak.exe','--report',destination],profile+'_memory')
        memory=json.loads(destination.read_text());assert memory['status']=='passed' and len(memory['measurements'])==4
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references,memory=memory['measurements']);save()
        print(profile+': '+str(len(tests))+' suites, 5 guards and full corpora validated; SVD-basis differences remain explicit',flush=True)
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
    report.update(status='validated_with_svd_basis_certificates',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        path=OUT/'report.json'
        if path.exists():
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error));path.write_text(json.dumps(result,indent=2)+'\n')
        raise
