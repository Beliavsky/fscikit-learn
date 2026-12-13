"""Validate RANSAC neighbors/kernel/dummy RANSAC bases and remove owned builds."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from build_ransac_neighbors_kernel_dummy import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ransac-neighbors-kernel-dummy-')
    archive,=list((work/'consumer/build').rglob('libransac-neighbors-kernel-dummy-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_ransac_neighbors_kernel_dummy_driver.f90'
    for p in [Path(__file__),driver,ROOT/'app/reference_ransac_neighbors_kernel_dummy_guards.f90',ROOT/'app/reference_ransac_bases_driver.f90',ROOT/'validation/compare_ransac_bases.py',ROOT/'validation/compare_ransac_controls.py',ROOT/'app/reference_neighbor_outputs_driver.f90',ROOT/'app/reference_kernel_ridge_driver.f90',ROOT/'validation/compare_neighbor_outputs.py',ROOT/'validation/compare_kernel_ridge.py',ROOT/'app/reference_numpy_tanh_driver.f90',ROOT/'validation/compare_numpy_tanh.py',ROOT/'validation/numpy_tanh_provenance.json',ROOT/'LICENSES/numpy-SVML-LICENSE']:inputs[str(p)]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',TEMP=str(work),TMP=str(work))
    inputs[str(ROOT/'validation/compare_ransac_neighbors_kernel_dummy.py')]=sha(ROOT/'validation/compare_ransac_neighbors_kernel_dummy.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            flags.append('-O3')
            for name in ['sklearn_numpy_tanh','sklearn_kernel_dispatch','sklearn_public_kernels','sklearn_kernel_ridge','sklearn_linear_model']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_ransac_neighbors_kernel_dummy_driver','reference_ransac_bases_driver','reference_ransac_neighbors_kernel_dummy_guards','reference_neighbor_outputs_driver','reference_kernel_ridge_driver','reference_numpy_tanh_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        tanh_report=OUT/(profile+'_numpy_tanh.json')
        run([sys.executable,ROOT/'validation/compare_numpy_tanh.py','--executable',folder/'reference_numpy_tanh_driver.exe','--report',tanh_report],profile+'_numpy_tanh')
        tanh_result=json.loads(tanh_report.read_text());assert tanh_result['status']=='passed' and tanh_result['bitwise'] and tanh_result['cases']==98374
        for path,h in tanh_result['inputs'].items():assert sha(path)==h;inputs[path]=h
        guards={};accepted_queries={}
        modes=[(kind,mode) for kind in range(4) for mode in ['missing_min','weight_length','query_width','query_nan_tail']]
        for kind,mode in modes:
            name=str(kind)+'_'+mode
            proc=subprocess.run([str(folder/'reference_ransac_neighbors_kernel_dummy_guards.exe'),str(kind),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
            output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+name+'.log')).write_text(output)
            if mode=='query_nan_tail' and kind in [0,1,3]:
                assert proc.returncode==0,(name,output)
                import numpy as np
                accepted_queries[name]=np.fromstring(proc.stdout,sep=' ');continue
            assert proc.returncode!=0 and 'fscikit-learn:' in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
            guards[name]=proc.returncode
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_ransac_neighbors_kernel_dummy.py','--driver',folder/'reference_ransac_neighbors_kernel_dummy_driver.exe','--output-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and set(result['source_guards'])==set(guards)
        assert set(result['source_acceptances'])==set(accepted_queries)
        for name,values in accepted_queries.items():np.testing.assert_allclose(values,result['source_acceptances'][name],rtol=3e-8,atol=3e-8)
        for path,h in result['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for category,script,exe,module in [('neighbors','compare_neighbor_outputs.py','reference_neighbor_outputs_driver.exe','sklearn_neighbors.f90'),('kernel_ridge','compare_kernel_ridge.py','reference_kernel_ridge_driver.exe','sklearn_kernel_ridge.f90')]:
            destination=OUT/(profile+'_'+category+'.json')
            run([sys.executable,ROOT/'validation'/script,'--executable',folder/exe,'--report',destination]+(['--reference-cache',OUT/'kernel_ridge_source_cache.json'] if category=='kernel_ridge' else []),profile+'_'+category)
            record=json.loads(destination.read_text());retained[category]=record['configurations']
            assert sha(ROOT/'src'/module)==record['source_sha256'] and sha(ROOT/'validation'/script)==record['validator_sha256']
            if category=='neighbors':
                assert record['strict_parity'] and not record['differences']
                import sklearn.neighbors._regression as src_reg,sklearn.neighbors._base as src_base
                for source,h in [(Path(src_reg.__file__),record['provenance']['source_sha256']),(Path(src_base.__file__),record['provenance']['base_sha256'])]:
                    assert sha(source)==h;inputs[str(source)]=h
            else:
                for source,h in record['reference_provenance']['files'].items():assert sha(source)==h;inputs[source]=h
        destination=OUT/(profile+'_ransac_bases')
        run([sys.executable,ROOT/'validation/compare_ransac_bases.py','--driver',folder/'reference_ransac_bases_driver.exe','--output-dir',destination],profile+'_ransac_bases')
        record=json.loads((destination/'report.json').read_text());assert record['status']=='passed' and record['case_count']==522
        retained['ransac_bases']=record['case_count']
        for path,h in record['source_inputs'].items():assert sha(path)==h;inputs[path]=h
        report['profiles'][profile]=dict(tests=tests,guards=guards,accepted_queries=list(accepted_queries),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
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
