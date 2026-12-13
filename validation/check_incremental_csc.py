"""Validate IncrementalPCA CSC and thin updates in checked/O3 consumers and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
from build_incremental_csc import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-incremental-csc-')
    archive,=list((work/'consumer/build').rglob('libincremental-csc-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs']);drivers=['reference_incremental_csc_driver','reference_incremental_sparse_driver','reference_incremental_boundary_driver','reference_incremental_probability_driver','reference_incremental_pca_driver']
    scripts=['compare_incremental_csc','compare_incremental_sparse','compare_incremental_boundary','compare_incremental_probability_fit','compare_incremental_pca']
    for p in [OUT/'baseline_boundary.json',OUT/'sklearn_incremental_pca_before.f90',ROOT/'validation/build_incremental_csc_baseline.py',ROOT/'validation/check_incremental_csc_memory.py',ROOT/'validation/check_incremental_sparse_memory.py',Path(sys.executable),Path(__file__),*[ROOT/'validation'/(n+'.py') for n in scripts],*[ROOT/'app'/(n+'.f90') for n in drivers]]:inputs[str(p)]=sha(p)
    baseline=json.loads((OUT/'baseline_boundary.json').read_text())
    assert baseline['failures']==[164,165,166,167,172,173,174,175,180,181,182,183,188,189,190,191]
    assert (OUT/'sklearn_incremental_pca_before.f90').read_bytes()==subprocess.check_output(['git','show','f41b6ec4:src/sklearn_incremental_pca.f90'],cwd=ROOT)
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    # Record actual installed Source Python and compiled numerical dependencies.
    for name in ['sklearn.decomposition._incremental_pca','sklearn.decomposition._base',
                 'sklearn.utils.extmath','sklearn.utils.validation',
                 'scipy.linalg._decomp_svd','scipy.linalg._fblas',
                 'scipy.linalg._flapack','numpy._core._multiarray_umath','numpy','sklearn','scipy']:
        import importlib
        p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
    from threadpoolctl import threadpool_info
    for library in threadpool_info():
        p=Path(library['filepath']);inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),inputs=inputs,binary_inputs={},profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    experiments=json.loads((OUT/'experiments.json').read_text());inputs[str(OUT/'experiments.json')]=sha(OUT/'experiments.json')
    for files in experiments.values():
        for p,details in files.items():
            assert Path(p).is_relative_to(work) and sha(p)==details['sha256']
            if Path(p).suffix=='.exe':report['binaries'][p]=details
            else:report['artifacts'][p]=details['sha256']
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(command,label,allow_failure=False):
        with (OUT/(label+'.log')).open('w') as log:
            process=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if process.returncode and not allow_failure:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
        return process.returncode
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            obj=folder/'sklearn_incremental_pca.o'
            run([FC,*flags,'-O3','-c',ROOT/'src/sklearn_incremental_pca.f90','-o',obj],profile+'_decomposition')
            assert sha(folder/'sklearn_incremental_pca.mod')==sha(mods['sklearn_incremental_pca'])
            objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=list(TESTS) if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+drivers:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        native=folder/'test_incremental_csc.exe' if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem=='test_incremental_csc')
        guards=dict(partial='IncrementalPCA.partial_fit does not support sparse input',nan='IncrementalPCA sparse input must be finite',width='IncrementalPCA feature count mismatch',inverse_width='IncrementalPCA component width mismatch',unfitted='IncrementalPCA is not fitted')
        for case,message in guards.items():
            proc=subprocess.run([str(native),case],env=env,capture_output=True,text=True)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+case+'.log')).write_text(output)
            assert proc.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
        memory={}
        for script,test in [('check_incremental_csc_memory','test_incremental_csc'),('check_incremental_sparse_memory','test_incremental_sparse')]:
            exe=folder/(test+'.exe') if profile=='optimized' else next(Path(p) for p in package['binaries'] if Path(p).stem==test)
            destination=OUT/(profile+'_'+script+'.json')
            run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',exe,'--report',destination],profile+'_'+script)
            result=json.loads(destination.read_text());assert result['passed'] and result['peak_working_set_bytes']<128*1024**2
            memory[script]=dict(peak_working_set_bytes=result['peak_working_set_bytes'],report_sha256=sha(destination))
        references={}
        for script,driver in zip(scripts,drivers):
            destination=OUT/(profile+'_'+script+'.json')
            cmd=[sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--report',destination]
            code=run(cmd,profile+'_'+script,allow_failure=script=='compare_incremental_boundary')
            result=json.loads(destination.read_text())
            if script=='compare_incremental_boundary':
                assert code==(1 if result['failures'] else 0) and set(result['failures'])<=set(baseline['failures'])
                for index in result['failures']:
                    row=result['records'][index];old=baseline['records'][index]
                    assert row['config']==old['config'] and row['config']['dataset']=='offset' and row['config']['w']==1
                    assert row['source_error'] is None and row['returncode']==0
                    assert set(row['differences'])<=set(old['differences'])<={'train','query'}
            else:assert code==0 and not result.get('failures')
            count=result.get('configurations',24 if script=='compare_incremental_pca' else None)
            from compare_incremental_csc import fixtures
            expected=dict(compare_incremental_csc=len(list(fixtures())),compare_incremental_sparse=2*3*3*2*3*3,compare_incremental_boundary=6*2*2*2*4,compare_incremental_probability_fit=2*3*2*3*2*2,compare_incremental_pca=24)
            assert count==expected[script],(script,count)
            references[script]=dict(configurations=count,report_sha256=sha(destination))
            if script=='compare_incremental_boundary':references[script]['preexisting_strict_failures']=result['failures']
            if script=='compare_incremental_csc':
                assert result['status']=='passed'
                references[script].update(accepted=result['accepted'],rejected=result['rejected'],maximum_absolute_error=result['maximum_absolute_error'])
            if script=='compare_incremental_pca':assert len(result['checks'])==264 and all(x['passed'] for x in result['checks'])
            for p,h in result.get('inputs_sha256',{}).items():
                assert sha(p)==h
                if Path(p).is_relative_to(work):
                    assert p in report['binaries'] and report['binaries'][p]['sha256']==h
                    report['binary_inputs'][p]=h
                else:inputs[p]=h
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references,memory=memory);save()
        count=len(references['compare_incremental_boundary']['preexisting_strict_failures'])
        print(profile+': new cases, '+str(len(tests))+' suites, 5 guards and two memory caps PASS; '+str(count)+' pre-existing strict boundary differences retained',flush=True)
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
    known=any(v['references']['compare_incremental_boundary']['preexisting_strict_failures'] for v in report['profiles'].values())
    report.update(status='validated_with_preexisting_source_differences' if known else 'passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        path=OUT/'report.json'
        if path.exists():
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error));path.write_text(json.dumps(result,indent=2)+'\n')
        raise
