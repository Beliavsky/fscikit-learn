"""Validate kernel feature compositions and remove owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile,shutil
import sklearn
from sklearn.kernel_approximation import RBFSampler,Nystroem,AdditiveChi2Sampler,SkewedChi2Sampler,PolynomialCountSketch
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from build_kernel_feature_composition import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-kernel-feature-composition-')
    archive,=list((work/'consumer/build').rglob('libkernel-feature-composition-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_kernel_feature_composition_driver.f90'
    for p in [Path(__file__),driver,*[ROOT/'app'/(n+'.f90') for n in ['reference_rbf_features_driver', 'reference_nystroem_driver', 'reference_nystroem_csr_driver', 'reference_chi2_samplers_driver', 'reference_polynomial_count_sketch_driver']],*[ROOT/'validation'/n for n in ['compare_rbf_features.py', 'compare_nystroem.py', 'compare_nystroem_csr.py', 'compare_chi2_samplers.py', 'compare_polynomial_count_sketch.py', 'compare_csr_projections.py']]]:inputs[str(p)]=sha(p)
    for obj in [RBFSampler,Nystroem,AdditiveChi2Sampler,SkewedChi2Sampler,PolynomialCountSketch,Pipeline,FeatureUnion,ColumnTransformer,GridSearchCV]:
        p=inspect.getsourcefile(obj);inputs[p]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    inputs[str(ROOT/'validation/compare_kernel_feature_composition.py')]=sha(ROOT/'validation/compare_kernel_feature_composition.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_kernel_composition','sklearn_feature_composition','sklearn_search_adapters']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_kernel_feature_composition_driver', 'reference_rbf_features_driver', 'reference_nystroem_driver', 'reference_nystroem_csr_driver', 'reference_chi2_samplers_driver', 'reference_polynomial_count_sketch_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards=dict(skew_sparse='SkewedChi2Sampler requires dense input',interval_negative='AdditiveChi2 sample_interval parameter must be nonnegative or None',inverse='Pipeline step has no inverse_transform',weights='Pipeline final transformer has no native fit weights')
        if profile=='optimized':
            for case,message in guards.items():
                result=subprocess.run([str(folder/'test_kernel_feature_composition.exe'),case],env=env,capture_output=True,text=True)
                output=result.stdout+result.stderr;(OUT/(profile+'_'+case+'.log')).write_text(output)
                assert result.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_kernel_feature_composition.py','--executable',folder/'reference_kernel_feature_composition_driver.exe','--results-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and not result['failures']
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        retained={}
        for script,driver in [('compare_rbf_features','reference_rbf_features_driver'),('compare_nystroem','reference_nystroem_driver'),('compare_nystroem_csr','reference_nystroem_csr_driver'),('compare_chi2_samplers','reference_chi2_samplers_driver'),('compare_polynomial_count_sketch','reference_polynomial_count_sketch_driver')]:
            destination=OUT/(profile+'_'+script+'.json')
            extra=['--profile',profile] if script!='compare_polynomial_count_sketch' else []
            run([sys.executable,ROOT/'validation'/(script+'.py'),'--executable',folder/(driver+'.exe'),'--report',destination,*extra],profile+'_'+script)
            record=json.loads(destination.read_text());retained[script]=len(record['checks'])
            legacy=[]
            if script=='compare_chi2_samplers':legacy=[f'chi2_{seed}.txt' for seed in [7,42,2026]]+[f'chi2_actual_{seed}.txt' for seed in [7,42,2026]]
            if script=='compare_polynomial_count_sketch':legacy=['polynomial_count_sketch_input.txt','polynomial_count_sketch_output.txt']
            target=OUT/(profile+'_legacy_payloads');target.mkdir(exist_ok=True)
            for name in legacy:shutil.copy2(ROOT/'validation/results'/name,target/name)
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']),retained=retained);save()
        print(profile+': '+str(len(tests))+' suites, 4 guards and '+str(len(result['cases']))+' kernel feature composition configurations PASS',flush=True)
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
