"""Validate dense classifier explicit-fold solver refits and existing weighted/composition contracts.

Pass an existing owned workspace to reuse its fpm compilation cache. Every
tracked numerical input is frozen, and dependency interfaces are checked.
Use --results-dir for a separate audit and --source-reference to replay
hash-verified sklearn source fixtures against freshly compiled native code.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/ridge_classifier_explicit_refit'
MODULES = ['sklearn_fold_splitters','sklearn_classifier_scorers','sklearn_sparse_classifier_cv','sklearn_ridge_classification','sklearn_sparse_ridge_cv','sklearn_weighted_linear','sklearn_model_selection','sklearn_base_dispatch','sklearn_search_adapters']
TESTS = ['test_ridge_classifier_explicit_refit','test_ridge_classifier_dense_gram','test_ridge_classifier_solver_search','test_ridge_classifier_scalar_weights','test_ridge_class_cv_sparse','test_ridge_class_cv_scoring','test_ridge_class_cv_folds','test_ridge_class_cv_search','test_ridge_classification','test_ridge_matrix_classification','test_group_splitters','test_resampling','test_train_test_split','test_ridge_cv_gcv_mode','test_ridge_cv_csc','test_ridge_cv_sparse','test_ridge_cv_per_target','test_ridge_cv_matrix','test_ridge_cv_splits','test_ridge_cv_registry','test_ridge_cv_scoring','test_ridge_cv_results','test_ridge_cv_weights','test_selection','test_stacking','test_ridge_estimator_solvers',
 'test_ridge_solver','test_pipeline','test_search','test_pipeline_selection','test_sparse_model_selection']



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',nargs='?',type=Path)
    parser.add_argument('--results-dir',type=Path,default=OUT)
    parser.add_argument('--source-reference',type=Path)
    args=parser.parse_args()
    OUT=args.results_dir.resolve()
    assert OUT.is_relative_to((ROOT/'validation/results').resolve()) and OUT!=(ROOT/'validation/results').resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    work = args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix='fsklearn-classifier-folds-'))
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-classifier-folds-')
    (OUT/'workspace.txt').write_text(str(work)+'\n')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    fpm = ROOT/'validation/tools/fpm-0.14.0.exe'
    shim = ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
    env = dict(os.environ, PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONHASHSEED='0')
    inputs = [fc, fpm, shim]
    tracked = subprocess.run(['git','ls-files'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    inputs += [ROOT/p for p in tracked if (p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
        or p.startswith('validation/') and p.endswith('.py') or p in ['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md'])]
    inputs += [ROOT/p for p in ['test/test_ridge_classifier_explicit_refit.f90','validation/check_ridge_classifier_explicit_refit.py','validation/ridge_classifier_explicit_refit_sources.json','test/test_ridge_classifier_dense_gram.f90','validation/check_ridge_classifier_dense_gram.py',
        'validation/compare_ridge_classifier_dense_gram.py','validation/ridge_classifier_dense_gram_sources.json',
        'test/test_ridge_classifier_solver_search.f90','test/test_ridge_classifier_scalar_weights.f90',
        'app/reference_ridge_classifier_solver_driver.f90','validation/check_ridge_classifier_solvers.py',
        'validation/compare_ridge_classifier_solvers.py','validation/ridge_classifier_solvers_sources.json',
        'src/sklearn_sparse_classifier_cv.f90','test/test_ridge_class_cv_sparse.f90',
        'app/reference_ridge_class_cv_sparse_driver.f90','validation/check_ridge_class_cv_sparse.py',
        'validation/compare_ridge_class_cv_sparse.py','validation/ridge_class_cv_sparse_sources.json',
        'src/sklearn_classifier_scorers.f90','test/test_ridge_class_cv_scoring.f90',
        'app/reference_ridge_class_cv_scoring_driver.f90','validation/check_ridge_class_cv_scoring.py',
        'validation/compare_ridge_class_cv_scoring.py','validation/ridge_class_cv_scoring_sources.json',
        'src/sklearn_fold_splitters.f90','test/test_ridge_class_cv_folds.f90','test/test_ridge_class_cv_search.f90',
        'app/reference_ridge_class_cv_folds_driver.f90','validation/check_ridge_class_cv_folds.py',
        'validation/compare_ridge_class_cv_folds.py','validation/ridge_class_cv_folds_sources.json',
        'test/test_ridge_cv_gcv_mode.f90','app/reference_ridge_cv_gcv_mode_driver.f90',
        'validation/check_ridge_cv_gcv_mode.py','validation/compare_ridge_cv_gcv_mode.py','validation/ridge_cv_gcv_mode_sources.json',
        'validation/audit_ridge_cv_gcv_mode.py',
        'test/test_ridge_cv_csc.f90','app/reference_ridge_cv_csc_driver.f90',
        'validation/check_ridge_cv_csc.py','validation/compare_ridge_cv_csc.py','validation/ridge_cv_csc_sources.json',
        'src/sklearn_sparse_ridge_cv.f90','test/test_ridge_cv_sparse.f90','app/reference_ridge_cv_sparse_driver.f90',
        'validation/check_ridge_cv_sparse.py','validation/compare_ridge_cv_sparse.py','validation/ridge_cv_sparse_sources.json',
        'test/test_ridge_cv_per_target.f90','app/reference_ridge_cv_per_target_driver.f90',
        'validation/check_ridge_cv_per_target.py','validation/compare_ridge_cv_per_target.py',
        'validation/ridge_cv_per_target_sources.json','test/test_ridge_cv_matrix.f90','app/reference_ridge_cv_matrix_driver.f90',
        'validation/check_ridge_cv_matrix.py','validation/compare_ridge_cv_matrix.py',
        'validation/ridge_cv_matrix_sources.json','test/test_ridge_cv_splits.f90','app/reference_ridge_cv_splits_driver.f90',
        'validation/check_ridge_cv_splits.py','validation/compare_ridge_cv_splits.py',
        'validation/ridge_cv_splits_sources.json','test/test_ridge_cv_registry.f90','app/reference_ridge_cv_registry_driver.f90',
        'validation/check_ridge_cv_registry.py','validation/compare_ridge_cv_registry.py',
        'validation/ridge_cv_registry_sources.json','test/test_ridge_cv_scoring.f90','app/reference_ridge_cv_scoring_driver.f90',
        'validation/check_ridge_cv_scoring.py','validation/compare_ridge_cv_scoring.py',
        'validation/ridge_cv_scoring_sources.json','test/test_ridge_cv_results.f90','app/reference_ridge_cv_results_driver.f90',
        'validation/check_ridge_cv_results.py','validation/compare_ridge_cv_results.py',
        'validation/ridge_cv_results_sources.json','test/test_ridge_cv_weights.f90',
        'app/reference_ridge_cv_weights_driver.f90','validation/compare_ridge_cv_weights.py',
        'validation/check_ridge_cv_weights.py','validation/ridge_cv_weights_sources.json',
        'validation/audit_ridge_cv_baseline.py'] if ROOT/p not in inputs]
    frozen = {str(p.resolve()): sha(p) for p in inputs}
    result = dict(status='running', workspace=str(work), inputs=frozen, commands=[], artifacts={}, binaries={}, profiles={})

    def save():
        (OUT/'report.json').write_text(json.dumps(result, indent=2)+'\n')

    def run(command, **kwargs):
        command = list(map(str, command))
        result['commands'].append(command)
        save()
        if 'input' not in kwargs:
            kwargs.setdefault('stdin', subprocess.DEVNULL)
        return subprocess.run(command, env=env, **kwargs)

    def record(path):
        result['binaries'][str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
        save()

    consumer = work/'consumer'
    (consumer/'app').mkdir(parents=True, exist_ok=True)
    code = (ROOT/'test/test_ridge_classifier_explicit_refit.f90').read_text()
    for module in ('sklearn_ridge_classification',):
        code = code.replace('use '+module+',', 'use sklearn,')
    (consumer/'app/main.f90').write_text(code)
    (consumer/'fpm.toml').write_text('name="classifier-fold-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    with (OUT/'package.log').open('w') as log:
        p = run([fpm, 'run', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe',
                 '--c-flag', '-std=c99 -Wall -Wextra -Werror', '--flag',
                 '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow', '--link-flag',
                 '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'],
                cwd=consumer, stdout=log, stderr=subprocess.STDOUT)
    result['package_returncode'] = p.returncode
    save()
    assert p.returncode == 0 and 'Wide classifier explicit folds and plans match analytic weighted refits without preliminary SVD' in (OUT/'package.log').read_text()
    deps = work/'deps'
    deps.mkdir(exist_ok=True)
    archives = list((consumer/'build').rglob('libclassifier-fold-consumer.a'))
    assert len(archives) == 1
    for path, name in [(archives[0], 'dependency.a'), (shim, 'windows_locale_copy.o')] + [
            (p, p.name) for p in (consumer/'build').rglob('*.mod')]:
        target = deps/name
        shutil.copy2(path, target)
        result['artifacts'][str(target)] = sha(target)
    for p in (consumer/'build').rglob('*.exe'):
        record(p)
    print('fpm facade consumer PASS', flush=True)
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    # Rebuild the historical comparison executable on every run: validation
    # cleanup deliberately removes executables, while dependency snapshots stay.
    old_manifest=ROOT/'validation/results/gaussian_shared_numerics/report.json'
    old=json.loads(old_manifest.read_text())
    assert all(sha(p)==h for p,h in old['artifacts'].items())
    old_deps=Path((old_manifest.parent/'workspace.txt').read_text().strip())/'deps'
    legacy_folder=work/'legacy_baseline'
    legacy_folder.mkdir(exist_ok=True)
    historical=run(['git','show','b8e3d6d:app/reference_driver.f90'],cwd=ROOT,capture_output=True,text=True,check=True)
    legacy_source=legacy_folder/'reference_driver.f90'
    legacy_source.write_text(historical.stdout)
    legacy_exe=legacy_folder/'reference_driver.exe'
    with (OUT/'legacy_build.log').open('w') as log:
        run([fc,'-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface',
             '-ffree-form',*checked,'-I'+str(old_deps),'-J'+str(legacy_folder),legacy_source,
             old_deps/'dependency.a',old_deps/'windows_locale_copy.o','-static-libgfortran',
             '-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',legacy_exe],
            cwd=legacy_folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    record(legacy_exe)
    result['legacy_baseline']=dict(revision='b8e3d6d',source=str(legacy_source),
        source_sha256=sha(legacy_source),manifest=str(old_manifest),manifest_sha256=sha(old_manifest),
        artifacts=old['artifacts'])
    save()
    for profile in ('checked', 'optimized'):
        folder = work/profile
        folder.mkdir(exist_ok=True)
        flags = ['-pipe', '-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface',
                 '-ffree-form', '-I'+str(folder), '-I'+str(deps), '-J'+str(folder)]
        current = dict(status='running', tests=[], references=[], interfaces={}, strict_failures=0)
        result['profiles'][profile] = current
        objects = []
        with (OUT/(profile+'.log')).open('w') as log:
            for module in MODULES:
                obj = folder/(module+'.o')
                run([fc, *flags, *(['-O3'] if profile == 'optimized' else checked), '-c',
                     ROOT/'src'/(module+'.f90'), '-o', obj], stdout=log, stderr=subprocess.STDOUT, check=True)
                assert sha(folder/(module+'.mod')) == sha(deps/(module+'.mod')), module
                current['interfaces'][module] = sha(folder/(module+'.mod'))
                objects.append(obj)

            def compile_driver(source,suffix=""):
                exe = work/profile/(source.stem+suffix+'.exe')
                run([fc, *flags, *checked, source, *objects, deps/'dependency.a', deps/'windows_locale_copy.o',
                     '-static-libgfortran', '-Wl,--wrap=setlocale', '-Wl,--strip-debug', '-o', exe],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
                record(exe)
                return exe

            for test in TESTS:
                exe = compile_driver(ROOT/'test'/(test+'.f90'))
                p = run([exe], capture_output=True, text=True)
                current['tests'].append(dict(test=test, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
                save()
                assert p.returncode == 0, current['tests'][-1]
            for driver, validator, label in (
                ('reference_ridge_class_cv_scoring_driver','compare_ridge_classifier_dense_gram.py','dense_gram'),
                ('reference_ridge_classifier_solver_driver','compare_ridge_classifier_solvers.py','classifier_solvers'),
                ('reference_ridge_class_cv_sparse_driver','compare_ridge_class_cv_sparse.py','class_sparse'),
                ('reference_ridge_class_cv_scoring_driver','compare_ridge_class_cv_scoring.py','class_scoring'),
                ('reference_ridge_class_cv_folds_driver','compare_ridge_class_cv_folds.py','class_folds'),
                ('reference_ridge_classification_driver','compare_ridge_classification.py','class_legacy'),
                ('reference_ridge_matrix_classification_driver','compare_ridge_matrix_classification.py','class_matrix'),
                ('reference_ridge_cv_gcv_mode_driver','compare_ridge_cv_gcv_mode.py','gcv_mode'),
                ('reference_ridge_cv_csc_driver','compare_ridge_cv_csc.py','csc'),
                ('reference_ridge_cv_sparse_driver','compare_ridge_cv_sparse.py','sparse'),
                ('reference_ridge_cv_per_target_driver','compare_ridge_cv_per_target.py','per_target'),
                ('reference_ridge_cv_matrix_driver','compare_ridge_cv_matrix.py','matrix'),
                ('reference_ridge_cv_splits_driver','compare_ridge_cv_splits.py','splits'),
                ('reference_ridge_cv_registry_driver','compare_ridge_cv_registry.py','registry'),
                ('reference_ridge_cv_scoring_driver','compare_ridge_cv_scoring.py','scoring'),
                ('reference_ridge_cv_results_driver','compare_ridge_cv_results.py','stored'),
                ('reference_ridge_cv_weights_driver','compare_ridge_cv_weights.py','direct'),
                ('reference_stacking_driver','compare_stacking.py','stacking'),
                ('reference_driver','compare_sklearn.py','baseline')):
                exe = compile_driver(ROOT/'app'/(driver+'.f90'),'_dense_gram' if label=='dense_gram' else '')
                dest = OUT/(label+'_'+profile+'.json')
                if label in ['dense_gram','classifier_solvers','class_sparse','class_scoring','class_folds','gcv_mode','csc','sparse','direct','stored','scoring','registry','splits','matrix','per_target']:
                    command = [sys.executable,ROOT/'validation'/validator,'--executable',exe,'--report',dest]
                elif label in ['class_legacy','class_matrix']:
                    command = [sys.executable,ROOT/'validation'/validator,'--exe',exe,'--report',dest]
                elif label=='stacking':
                    folder = OUT/('stacking_'+profile)
                    folder.mkdir(exist_ok=True)
                    command = [sys.executable,ROOT/'validation'/validator,'--executable',exe,'--results-dir',folder]
                else:
                    assert all(sha(p)==h for p,h in old['artifacts'].items())
                    command = [sys.executable,ROOT/'validation/audit_ridge_cv_baseline.py',
                        '--executable',exe,'--legacy',legacy_exe,'--report',dest]
                if label=='class_sparse':
                    source_reference=OUT/'class_sparse_checked.json' if profile=='optimized' else args.source_reference
                    if source_reference is not None:command += ['--source-reference',source_reference]
                p = run(command,capture_output=True,text=True)
                current['last_reference_output']=dict(label=label,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
                save()
                if label=='stacking' and (folder/'stacking_checked.json').exists():
                    shutil.copy2(folder/'stacking_checked.json',dest)
                current['references'].append(dict(label=label,returncode=p.returncode,
                    stdout=p.stdout,stderr=p.stderr,report=str(dest),
                    sha256=sha(dest) if dest.exists() else None))
                save()
                print(profile,label,p.returncode,p.stdout[-3000:],p.stderr[-2000:],flush=True)
                assert dest.exists()
                if label in ['direct','sparse','csc','class_scoring','class_sparse','dense_gram']:
                    data=json.loads(dest.read_text())
                    assert p.returncode==bool(data['failures'])
                    if label=='dense_gram':
                        assert (data['configurations'],data['cases'],data['groups'],data['matching_rejections'])==(1440,1440,15840,2)
                        assert all(f.get('numerical_boundary') or f.get('only_nonfinite_zero_weight_rows') for f in data['failures'])
                    if label=='class_sparse':
                        assert len(data['named_scorers'])==56
                        assert data['configurations']>6000 and data['cases']>4400
                        assert all(f.get('numerical_boundary') for f in data['failures']),data['failures']
                    if label=='class_scoring':
                        assert len(data['named_scorers'])==56 and len(data['failures'])==79
                        assert all(f['field']=='stored_results' and f['only_nonfinite_zero_weight_rows'] for f in data['failures'])
                    if label=='csc':
                        assert [(f['case'],f['field']) for f in data['failures']]==[(1002,k) for k in ['alpha','intercepts','coefficients','predictions','fitted_score']]
                    if label=='sparse':
                        assert [(f['case'],f['field']) for f in data['failures']]==[(1002,k) for k in ['alpha','intercepts','coefficients','predictions']]
                    current['strict_failures']+=len(data['failures'])
                    if label=='direct':
                        audit_report=OUT/('previous_output_'+profile+'.json')
                        audit_run=run([sys.executable,ROOT/'validation/audit_ridge_cv_gcv_mode.py',
                            '--new-report',dest,'--previous-report',ROOT/('validation/results/ridge_cv_gcv_mode/direct_'+profile+'.json'),
                            '--report',audit_report],capture_output=True,text=True)
                        current['previous_output_audit']=dict(report=str(audit_report),sha256=sha(audit_report) if audit_report.exists() else None,
                            returncode=audit_run.returncode,stdout=audit_run.stdout,stderr=audit_run.stderr)
                        save()
                        assert audit_run.returncode==0,current['previous_output_audit']

                else:
                    assert p.returncode==0,current['references'][-1]
                    if label=='classifier_solvers':
                        data=json.loads(dest.read_text())
                        assert (data['cases'],data['groups'],data['matching_rejections'],len(data['failures']))==(1104,6624,192,0)
                    if label=='baseline':
                        current['strict_failures']+=len(json.loads(dest.read_text())['strict_source_differences'])
        current['status']='complete_with_retained_failures' if current['strict_failures'] else 'complete'
        save()
    assert frozen == {p:sha(p) for p in frozen},'frozen input changed'
    assert all(sha(p)==h for p,h in result['artifacts'].items())
    result['status']='complete_with_retained_failures' if any(p['strict_failures'] for p in result['profiles'].values()) else 'complete'
    save()
    print('Validation complete; executable cleanup is a separate audited terminal step',flush=True)


if __name__=='__main__':
    main()
