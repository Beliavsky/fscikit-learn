"""Validate direct tree RANSAC and remove the complete owned build workspace."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys,tempfile,re
import sklearn
from build_ransac_trees import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DRIVERS=['reference_ransac_trees_driver','reference_ransac_trees_guards','reference_ransac_bases_driver','reference_ransac_neighbors_kernel_dummy_driver','reference_tree_regression_criteria_driver','reference_joint_tree_driver','reference_gbr_warm_driver','reference_gbc_warm_driver']
SCRIPTS=['compare_ransac_trees.py','compare_ransac_bases.py','compare_ransac_controls.py','compare_ransac_neighbors_kernel_dummy.py','compare_tree_regression_criteria.py','compare_joint_trees.py','compare_gb_warm_start.py','sklearn_tree_runtime.py','sklearn_feature_fixtures.py']

def main():
    assert sklearn.__version__=='1.6.1'
    package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ransac-trees-')
    archive,=list((work/'consumer/build').rglob('libransac-trees-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')};includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    for path in [Path(__file__),*[ROOT/'app'/(name+'.f90')for name in DRIVERS],*[ROOT/'validation'/name for name in SCRIPTS],OUT/'sklearn_linear_model_before.f90',OUT/'initial_base_probe.f90']:inputs[str(path)]=sha(path)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p)for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',TEMP=str(work),TMP=str(work))
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w')as log:p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save();raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    def record(path,binary=False):
        key=str(path);h=sha(path)
        if binary:report['binaries'][key]=dict(sha256=h,bytes=path.stat().st_size)
        else:report['artifacts'][key]=h
    def capture(hashes):
        for name,h in hashes.items():
            path=Path(name).resolve();assert sha(path)==h,name
            if path.is_relative_to(work):
                assert report['binaries'][str(path)]['sha256']==h
            else:inputs[str(path)]=h
    def runtime(data):
        for name,h in data['binary_sha256'].items():
            path=Path(sklearn.__file__).parent/name;assert sha(path)==h;inputs[str(path)]=h
    save()
    # The public RANSAC type layout is unchanged, so the previous module can
    # exercise the same minimal new-base call against the current primitives.
    before=(OUT/'sklearn_linear_model_before.f90').read_text();now=(ROOT/'src/sklearn_linear_model.f90').read_text()
    pattern=r'  type, extends\(linear_regression\) :: ransac_regressor.*?\n  end type'
    assert re.search(pattern,before,re.S).group()==re.search(pattern,now,re.S).group()
    base=work/'baseline';base.mkdir(exist_ok=True)
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(base),*['-I'+str(p)for p in includes],'-J'+str(base)]
    obj=base/'previous_linear.o';run([FC,*flags,'-c',OUT/'sklearn_linear_model_before.f90','-o',obj],'previous_linear_build');record(obj);record(base/'sklearn_linear_model.mod')
    exe=base/'previous_tree_ransac.exe';run([FC,*flags,OUT/'initial_base_probe.f90',obj,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],'previous_base_build');record(exe,True)
    proc=subprocess.run([str(exe)],env=env,cwd=ROOT,text=True,capture_output=True);output=proc.stdout+proc.stderr;(OUT/'previous_base.log').write_text(output)
    assert proc.returncode!=0 and 'RANSAC base is unsupported' in output,output
    report['previous_base_gate']=dict(returncode=proc.returncode,source_sha256=sha(OUT/'sklearn_linear_model_before.f90'));save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p)for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            flags.append('-O3')
            for name in ['sklearn_tree','sklearn_linear_model']:
                obj=folder/(name+'.o');run([FC,*flags,'-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);record(obj)
        tests=list(package['tests'])if profile=='checked'else []
        for name in (TESTS if profile=='optimized'else [])+DRIVERS:
            source=ROOT/('test'if name in TESTS else'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build');record(exe,True)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards={};accepted_queries={}
        modes=['missing_min','weight_length','query_width','query_nan_tail','dense_nan_fit','dense_nan_query','csr_nan_query','bad_seed_override','outer_bad_seed']
        import numpy as np
        for kind in range(2):
            for mode in modes:
                name=str(kind)+'_'+mode
                proc=subprocess.run([str(folder/'reference_ransac_trees_guards.exe'),str(kind),mode],env=env,cwd=ROOT,text=True,capture_output=True,timeout=60)
                output=proc.stdout+proc.stderr;(OUT/(profile+'_guard_'+name+'.log')).write_text(output)
                if mode in ['query_nan_tail','dense_nan_fit','dense_nan_query','bad_seed_override']:
                    assert proc.returncode==0,(name,output);accepted_queries[name]=np.fromstring(proc.stdout,sep=' ')
                else:
                    assert proc.returncode!=0 and 'fscikit-learn:'in output and not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(name,output);guards[name]=proc.returncode
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_ransac_trees.py','--driver',folder/'reference_ransac_trees_driver.exe','--output-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and result['case_count']==432
        assert set(guards)==set(result['source_guards']) and set(accepted_queries)==set(result['source_acceptances'])
        for name,values in accepted_queries.items():np.testing.assert_allclose(values,result['source_acceptances'][name],rtol=3e-8,atol=3e-8)
        capture(result['source_inputs']);retained={}
        for key,script,driver,count in [('ransac_bases','compare_ransac_bases.py','reference_ransac_bases_driver',522),('ransac_neighbors','compare_ransac_neighbors_kernel_dummy.py','reference_ransac_neighbors_kernel_dummy_driver',432)]:
            destination=OUT/(profile+'_'+key)
            run([sys.executable,ROOT/'validation'/script,'--driver',folder/(driver+'.exe'),'--output-dir',destination],profile+'_'+key)
            data=json.loads((destination/'report.json').read_text());assert data['status']=='passed' and data['case_count']==count
            capture(data['source_inputs']);retained[key]=count
        destination=OUT/(profile+'_criteria.json')
        run([sys.executable,ROOT/'validation/compare_tree_regression_criteria.py','--executable',folder/'reference_tree_regression_criteria_driver.exe','--profile',profile,'--report',destination],profile+'_criteria')
        data=json.loads(destination.read_text());capture(data['hashes']);retained['tree_criteria']=data['fixtures']
        destination=OUT/(profile+'_joint.json')
        run([sys.executable,ROOT/'validation/compare_joint_trees.py','--executable',folder/'reference_joint_tree_driver.exe','--report',destination],profile+'_joint')
        data=json.loads(destination.read_text());assert data['failed_configurations']==0;capture(data['sha256']);runtime(data['runtime']);retained['joint_trees']=data['configurations']
        for kind,driver in [('regression','reference_gbr_warm_driver'),('classification','reference_gbc_warm_driver')]:
            destination=OUT/(profile+'_gb_'+kind+'.json')
            run([sys.executable,ROOT/'validation/compare_gb_warm_start.py','--kind',kind,'--executable',folder/(driver+'.exe'),'--report',destination],profile+'_gb_'+kind)
            data=json.loads(destination.read_text());assert data['failed_configurations']==0;capture(data['sha256']);runtime(data['runtime']);retained['gb_'+kind]=data['configurations']
        report['profiles'][profile]=dict(tests=tests,guards=guards,accepted_queries=list(accepted_queries),reference_report_sha256=sha(reference/'report.json'),cases=432,retained=retained);save()
        print(profile+': '+str(len(tests))+' suites and 432 direct tree RANSAC cases PASS',flush=True)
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
