"""Logistic L-BFGS coherent builds, Source routes and legacy regressions."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys

TESTS=['test_linear','test_weighted_classifiers','test_logistic_cv','test_logistic_cv_dispatch','test_multiclass','test_multioutput',
 'test_classifier_chain','test_calibrated','test_pipeline','test_pipeline_matrix','test_pipeline_classification','test_pipeline_supervised',
 'test_pipeline_selection','test_column_transformer','test_feature_union','test_frozen','test_search','test_matrix_search','test_validation',
 'test_matrix_validation','test_voting','test_bagging','test_stacking','test_recursive_selection','test_sequential_selection','test_model_selection_features',
 'test_logistic_lbfgs','test_logistic_estimator_lbfgs','test_logistic_lbfgs_wide','test_logistic_controls','test_logistic_control_search','test_logistic_cv_layouts','test_logistic_cv_sparse','test_logistic_cv_sparse_wide','test_logistic_warm','test_logistic_warm_composites','test_logistic_warm_wide','test_sgd_clone','test_pa_warm_clone','test_cv_clone','test_logistic_newton_cg','test_logistic_newton_cg_wide']
DRIVERS=['reference_logistic_lbfgs_driver','reference_logistic_estimator_lbfgs_driver','reference_logistic_cv_driver','reference_logistic_controls_driver','reference_logistic_cv_layouts_driver','reference_logistic_cv_sparse_driver','reference_logistic_warm_driver','reference_logistic_newton_cg_driver','reference_logistic_cg_wolfe_driver']
SCRIPTS=['compare_logistic_lbfgs.py','compare_logistic_estimator_lbfgs.py','compare_logistic_cv_lbfgs.py','compare_logistic_cv.py','check_logistic_lbfgs_memory.py','compare_logistic_controls.py','compare_logistic_cv_controls.py','compare_logistic_cv_layouts.py','compare_logistic_cv_sparse.py','check_logistic_cv_sparse_memory.py','compare_logistic_warm.py','check_logistic_warm_memory.py','compare_logistic_newton_cg.py','compare_logistic_cg_wolfe.py','check_logistic_newton_cg_memory.py','diagnose_logistic_cg_layouts.py','diagnose_logistic_cg_typed_cv.py']


def retained_sources(root):
    def previous(name):
        return subprocess.run(['git','show','ee0d270:src/'+name],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    modified={'sklearn_linear_model.f90':{'logistic_fit_csr','logistic_fit_lbfgs','logistic_cv_fit_csr','logistic_fit_core','logistic_cv_prepare','logistic_cv_finish_lbfgs','logistic_cv_fit','logistic_decision','logistic_decision_csr','logistic_proba','logistic_proba_csr','logistic_predict','logistic_predict_csr'}}
    protected={}
    def bodies(text):
        result={}
        pattern=r'(?m)^  (?:recursive |pure |elemental )?(?:subroutine|function) (\w+)\b'
        for m in re.finditer(pattern,text):
            end=re.search(r'(?m)^  end (?:subroutine|function)\b',text[m.end():])
            assert end,m.group(1)
            result[m.group(1)]=text[m.start():m.end()+end.end()]
        return result
    for path in sorted((root/'src').glob('sklearn*.f90')):
        if path.name=='sklearn_logistic_newton_cg.f90':continue
        old=previous(path.name);new=path.read_text()
        if path.name not in modified:
            assert old==new,path.name
        else:
            prior=bodies(old);current=bodies(new)
            for name,body in prior.items():
                if name not in modified[path.name]:assert current[name]==body,(path.name,name)
            protected[path.name]=sorted(set(prior)-modified[path.name])
    prior=subprocess.run(['git','show','ee0d270:vendor/lbfgsb/src/lbfgsb.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    current=(root/'vendor/lbfgsb/src/lbfgsb.f90').read_text()
    assert current.replace('public :: setulb,dcsrch','public :: setulb',1)==prior
    provenance=json.loads((root/'vendor/lbfgsb/PROVENANCE.json').read_text())
    actual=hashlib.sha256((root/'vendor/lbfgsb/src/lbfgsb.f90').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert provenance['local_patches'][-1]['normalized_sha256']==actual
    return dict(baseline='ee0d270',unchanged_procedures=protected,other_sklearn_modules_unchanged=True,vendor_visibility_only_and_provenance_verified=True)


def affected_modules(root):
    sources, dependencies = {}, {}
    for path in (root/'src').glob('*.f90'):
        text = path.read_text()
        names = re.findall(r'(?im)^\s*module\s+(?!procedure\b|function\b|subroutine\b)(\w+)', text)
        if not names:
            continue
        assert len(names) == 1, path
        name = names[0].lower(); sources[name] = path
        dependencies[name] = {s.lower() for s in re.findall(r'(?im)^\s*use\s+(\w+)', text)}
    affected = {'sklearn_logistic_lbfgs','sklearn_linear_model','sklearn_search_adapters'}
    while True:
        expanded = affected | {n for n, d in dependencies.items() if d & affected}
        if expanded == affected:
            break
        affected = expanded
    order, done = [], set()
    while done != affected:
        ready = sorted(n for n in affected-done if not ((dependencies[n] & affected)-done))
        assert ready, 'module dependency cycle'
        order.extend(ready); done.update(ready)
    return [(n, sources[n]) for n in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve(); work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True); a.report.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = affected_modules(root); vendor = sorted((root/'vendor/arpack/src').glob('*.f90'))
    files = [*[p for _, p in modules], *vendor, *sorted((root/'vendor/lbfgsb').rglob('*.f90')),root/'vendor/lbfgsb/PROVENANCE.json',root/'vendor/lbfgsb/README.fscikit.md',root/'vendor/lbfgsb/License.txt', root/'vendor/arpack/PROVENANCE.json',
             root/'src/sklearn_sparse.f90', root/'src/sklearn_sparse_moments.f90', root/'src/sklearn_common.f90',
             *[root/'test'/(n+'.f90') for n in TESTS], *[root/'app'/(n+'.f90') for n in DRIVERS],
             *[root/'validation'/n for n in SCRIPTS], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', *[p for p in (root/'LICENSES').iterdir() if p.is_file()],
             *[p for p in deps.iterdir() if p.is_file()]]
    import importlib
    source_modules=['numpy._core._multiarray_umath','numpy.linalg._umath_linalg',
        'scipy.sparse._sparsetools','scipy.linalg._flapack','scipy.optimize._lbfgsb_py','scipy.optimize._lbfgsb',
        'sklearn.utils.optimize','scipy.optimize._linesearch','scipy.optimize._dcsrch','sklearn.linear_model._logistic','sklearn.linear_model._linear_loss','sklearn._loss.loss','sklearn._loss._loss']
    files += [Path(importlib.import_module(name).__file__) for name in source_modules]
    from threadpoolctl import threadpool_info
    files += [Path(item['filepath']) for item in threadpool_info()]
    files += [root/'validation/compare_incremental_sparse.py',Path(sys.executable)]
    frozen = {str(p): sha(p) for p in files}
    preserved = retained_sources(root)
    provenance = json.loads((root/'vendor/arpack/PROVENANCE.json').read_text())
    for item in provenance['files']:
        assert hashlib.sha256((root/item['local']).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == item['adapted_sha256_normalized_lf']
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    optimized = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    vendor_object=work/'lbfgsb_newton_cg.o'
    subprocess.run([str(fc),*flags,*checked,'-c',str(root/'vendor/lbfgsb/src/lbfgsb.f90'),'-o',str(vendor_object)],stdin=subprocess.DEVNULL,check=True)
    objects = [vendor_object]
    # Unchanged vendor kernels use the frozen checked dependency archive.
    for name, path in modules:
        obj = work/(name+'.o')
        scoped = optimized if name in {'sklearn_logistic_lbfgs','sklearn_logistic_newton_cg','sklearn_linear_model','sklearn_search_adapters'} else checked
        subprocess.run([str(fc), *flags, *scoped, '-c', str(path), '-o', str(obj)], stdin=subprocess.DEVNULL, check=True)
        objects.append(obj)
    binaries, native = {}, []
    for folder, names in [('test', TESTS), ('app', DRIVERS)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')),
                *map(str, objects), str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    guard=subprocess.run([binaries['test_logistic_warm_composites']['path'],'cv_parameter'],stdin=subprocess.DEVNULL,capture_output=True,text=True)
    assert guard.returncode!=0 and 'unsupported native search parameter: warm_start' in guard.stdout+guard.stderr
    guards=dict(cv_warm_parameter_rejected=True,returncode=guard.returncode,stdout=guard.stdout,stderr=guard.stderr)
    evidence={}
    for key,script,driver in [('core',SCRIPTS[0],DRIVERS[0]),('estimator',SCRIPTS[1],DRIVERS[1]),('cv',SCRIPTS[2],DRIVERS[2]),('controls',SCRIPTS[5],DRIVERS[3]),('typed_cv',SCRIPTS[6],DRIVERS[2]),('layouts',SCRIPTS[7],DRIVERS[4]),('sparse_cv',SCRIPTS[8],DRIVERS[5]),('warm',SCRIPTS[10],DRIVERS[6])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],'--report',str(report)],stdin=subprocess.DEVNULL)
        nested=json.loads(report.read_text());assert p.returncode==int(bool(nested['failures']))
        if key=='core':
            assert nested['configurations']==156
            for item in nested['records']:
                if item['differences']:
                    assert item['config']['kind']=='signed' and item['differences']==['n_iter'],item['case']
        elif key=='estimator':
            assert nested['configurations']==218
            for item in nested['records']:
                if item['differences']:
                    assert item['config']['kind']=='signed' and item['effective_weight_mass']>0 and min(item['weighted_class_masses'].values())<0,item['case']
                    assert set(item['differences'])<={'n_iter','intercept','decision'},item['case']
        elif key=='controls':
            assert nested['configurations']==381
            for item in nested['records']:
                if item['differences']:
                    assert item['config']['cw'] in {'zero','negative'} and min(item['effective_class_masses'].values())<=0,item['case']
                    assert set(item['differences'])<={'n_iter','coefficients','intercept','decision','probability','prediction'},item['case']
        elif key=='warm':
            assert nested['configurations']==111 and nested['successful_fits']==331 and nested['paired_rejections']==11
            assert not nested['failures']
        elif key=='sparse_cv':
            assert nested['configurations']==252
            for item in nested['records']:
                assert item['assignment_replay']['exact_selection'],item['case']
                if item['differences']:
                    assert set(item['differences'])<={'class_iterations','native_iterations','class_best','paths'},item['case']
                    if 'class_best' in item['differences']:assert item['assignment_replay']['source_best_same_C'],item['case']
                    if 'paths' in item['differences']:
                        certificate=item['gradient_certificate'];assert certificate and certificate['full_public_multinomial_point'],item['case']
                        assert abs(certificate['source']['loss']-certificate['native']['loss'])<1e-13,item['case']
                        assert max(certificate['source']['gradient_infinity_norm'],certificate['native']['gradient_infinity_norm'])<1e-7,item['case']
        elif key=='layouts':
            assert nested['configurations']==372
            for item in nested['records']:
                if item['differences']:
                    assert set(item['differences'])<={'class_iterations','native_iterations'},item['case']
                    assert item['config']['k']==2 and item['config']['multi']=='multinomial' and not item['config']['intercept'],item['case']
                    assert item['stopping_diagnostics'],item['case']
                    for diagnostic in item['stopping_diagnostics']:
                        assert diagnostic['duplicate_C'] and diagnostic['source']['gradient_infinity_norm']<diagnostic['tolerance']<diagnostic['native']['gradient_infinity_norm'],item['case']
        else:assert nested['configurations']==40 and not nested['failures']
        evidence[key]=dict(report=str(report),sha256=sha(report),strict_source_parity=not nested['failures'],strict_source_failures=nested['failures'])
    for key,script,driver,solver in [
        ('cg_core','compare_logistic_newton_cg.py','reference_logistic_newton_cg_driver',False),
        ('cg_wolfe','compare_logistic_cg_wolfe.py','reference_logistic_cg_wolfe_driver',False),
        ('cg_controls','compare_logistic_controls.py','reference_logistic_controls_driver',True),
        ('cg_warm','compare_logistic_warm.py','reference_logistic_warm_driver',True),
        ('cg_layouts','compare_logistic_cv_layouts.py','reference_logistic_cv_layouts_driver',True),
        ('cg_sparse_cv','compare_logistic_cv_sparse.py','reference_logistic_cv_sparse_driver',True),
        ('cg_cv','compare_logistic_cv_lbfgs.py','reference_logistic_cv_driver',True),
        ('cg_typed_cv','compare_logistic_cv_controls.py','reference_logistic_cv_driver',True)]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        command=[sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],'--report',str(report)]
        if solver:command+=['--solver','newton-cg']
        p=subprocess.run(command,stdin=subprocess.DEVNULL)
        nested=json.loads(report.read_text());assert p.returncode==int(bool(nested['failures']))
        if key=='cg_core':assert nested['configurations']==228 and nested['paired_rejections']==4 and not nested['failures']
        elif key=='cg_wolfe':
            assert nested['configurations']==8 and not nested['failures']
            assert {item['source_path'] for item in nested['records']}=={1,2,3}
            assert any(not item['source_ok'] for item in nested['records'])
        elif key=='cg_controls':
            assert nested['configurations']==381
            for item in nested['records']:
                if item['differences']:
                    assert item['config']['cw']=='negative' and min(item['effective_class_masses'].values())<0,item['case']
                    assert sum(item['effective_class_masses'].values())>0,item['case']
                    assert set(item['differences'])<={'n_iter','coefficients','intercept','decision','probability','prediction'},item['case']
        elif key=='cg_warm':
            assert nested['configurations']==111 and nested['successful_fits']==331 and nested['paired_rejections']==11 and not nested['failures']
        elif key=='cg_layouts':
            assert nested['configurations']==372 and nested['failures']==[361,363]
            for item in nested['records']:
                if item['differences']:
                    assert item['config']['tol']==0 and set(item['differences'])<={'class_iterations','native_iterations'},item['case']
            diagnostic=a.report.with_name(a.report.stem+'_cg_layouts_diagnostics.json')
            subprocess.run([sys.executable,str(root/'validation/diagnose_logistic_cg_layouts.py'),'--report',str(report),'--output',str(diagnostic)],stdin=subprocess.DEVNULL,check=True)
            evidence['cg_layouts_diagnostics']=dict(report=str(diagnostic),sha256=sha(diagnostic))
        elif key=='cg_sparse_cv':assert nested['configurations']==252 and not nested['failures']
        elif key=='cg_cv':assert nested['configurations']==40 and not nested['failures']
        elif key=='cg_typed_cv':
            assert nested['configurations']==40 and nested['failures']==[28,31]
            diagnostic=a.report.with_name(a.report.stem+'_cg_typed_cv_diagnostics.json')
            subprocess.run([sys.executable,str(root/'validation/diagnose_logistic_cg_typed_cv.py'),'--report',str(report),'--output',str(diagnostic)],stdin=subprocess.DEVNULL,check=True)
            evidence['cg_typed_cv_diagnostics']=dict(report=str(diagnostic),sha256=sha(diagnostic))
        evidence[key]=dict(report=str(report),sha256=sha(report),strict_source_parity=not nested['failures'],strict_source_failures=nested['failures'])
    # Retained legacy CV uses its existing explicit gauge/stationarity conventions.
    legacy_profile='checked' if a.profile=='checked' else 'release'
    subprocess.run([sys.executable,str(root/'validation'/SCRIPTS[3]),'--executable',binaries[DRIVERS[2]]['path'],'--profile',legacy_profile],stdin=subprocess.DEVNULL,check=True)
    report=root/'validation/results'/('logistic_cv_'+legacy_profile+'.json')
    copied=a.report.with_name(a.report.stem+'_legacy_cv.json');shutil.copy2(report,copied)
    evidence['legacy_cv']=dict(report=str(copied),sha256=sha(copied))
    report=a.report.with_name(a.report.stem+'_memory.json')
    subprocess.run([sys.executable,str(root/'validation'/SCRIPTS[4]),'--executable',binaries['test_logistic_lbfgs_wide']['path'],'--report',str(report)],stdin=subprocess.DEVNULL,check=True)
    memory=json.loads(report.read_text());assert memory['passed']
    evidence['wide_memory']=dict(report=str(report),sha256=sha(report))
    report=a.report.with_name(a.report.stem+'_cv_memory.json')
    subprocess.run([sys.executable,str(root/'validation'/SCRIPTS[9]),'--executable',binaries['test_logistic_cv_sparse_wide']['path'],'--report',str(report)],stdin=subprocess.DEVNULL,check=True)
    memory=json.loads(report.read_text());assert memory['passed'] and memory['peak_working_set_bytes']<memory['dense_design_bytes']
    evidence['cv_memory']=dict(report=str(report),sha256=sha(report))
    report=a.report.with_name(a.report.stem+'_warm_memory.json')
    subprocess.run([sys.executable,str(root/'validation'/SCRIPTS[11]),'--executable',binaries['test_logistic_warm_wide']['path'],'--report',str(report)],stdin=subprocess.DEVNULL,check=True)
    memory=json.loads(report.read_text());assert memory['passed'] and memory['peak_working_set_bytes']<memory['dense_design_bytes']
    evidence['warm_memory']=dict(report=str(report),sha256=sha(report))
    report=a.report.with_name(a.report.stem+'_cg_memory.json')
    subprocess.run([sys.executable,str(root/'validation/check_logistic_newton_cg_memory.py'),'--executable',binaries['test_logistic_newton_cg_wide']['path'],'--report',str(report)],stdin=subprocess.DEVNULL,check=True)
    memory=json.loads(report.read_text());assert memory['passed'] and memory['peak_working_set_bytes']<memory['dense_design_bytes']
    evidence['cg_memory']=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    assert all(sha(b['path'])==b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,guards=guards,evidence=evidence,binaries=binaries,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},rebuilt_modules=[n for n,_ in modules],vendor_provenance_verified=True,retained_sources_verified=preserved),indent=2)+'\n')
    print(a.profile,'Logistic Newton-CG profile COMPLETE (strict Source differences retained)',flush=True)

if __name__=='__main__':main()
