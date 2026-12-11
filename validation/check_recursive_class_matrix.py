"""Validate recursive matrix classification, then remove the temporary build.

Default execution builds a fresh checked fpm consumer. Development reuse is
allowed only with a passed package and unchanged frozen source/input hashes.
Optimized scope is the affected selector/composition modules; numerical leaf
dependencies keep their checked build, as in the earlier selector validations.
"""
from pathlib import Path
import argparse, hashlib, json, os, stat, subprocess, sys, tempfile
from build_recursive_class_matrix import build, ROOT, OUT, FC, TESTS
from compare_recursive_class_matrix import fixtures,source_case,write_input

MODULES = ['sklearn_response_storage', 'sklearn_matrix_classification', 'sklearn_classifier_response_scoring', 'sklearn_named_metrics', 'sklearn_recursive_bases', 'sklearn_recursive_scoring',
           'sklearn_recursive_selection', 'sklearn_feature_selection', 'sklearn_recursive_composition',
           'sklearn_feature_composition', 'sklearn_compose', 'sklearn_frozen', 'sklearn_calibrated_classifier',
           'sklearn_pipeline', 'sklearn_calibration', 'sklearn_search_adapters', 'sklearn_matrix_models',
           'sklearn_matrix_responses', 'sklearn_matrix_scorers', 'sklearn_metric_scorers', 'sklearn_scorers',
           'sklearn_search', 'sklearn_validation', 'sklearn']
DRIVERS = ['reference_recursive_class_matrix_driver', 'reference_recursive_matrix_driver', 'reference_recursive_log_proba_driver']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reuse-package', action='store_true'); ap.add_argument('--reuse-reference', action='store_true')
    ap.add_argument('--reference-cache',type=Path)
    args = ap.parse_args()
    package = read(OUT/'package_report.json') if args.reuse_package else build()
    assert package['status'] == 'passed' and len(package['tests']) == 7 and len(package['guards']) == 19
    assert all(sha(p) == h for p, h in package['inputs'].items())
    work = Path(package['workspace']).resolve(); consumer = work/'consumer'; assert consumer.is_dir()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-recursive-class-matrix-')
    archives = list((consumer/'build').rglob('librecursive-class-matrix-consumer.a')); assert len(archives) == 1
    archive = archives[0]; mods = {p.stem:p for p in (consumer/'build').rglob('*.mod')}
    includes = sorted({p.parent for p in mods.values()}); shim = work/'windows_locale_copy.o'
    inputs = dict(package['inputs'])
    if args.reference_cache: inputs[str(args.reference_cache.resolve())]=sha(args.reference_cache)
    for p in [Path(__file__), ROOT/'validation/compare_recursive_class_matrix.py', ROOT/'validation/compare_recursive_log_proba.py', ROOT/'validation/compare_recursive_matrix.py',
              *[ROOT/'app'/(name+'.f90') for name in DRIVERS]]:
        inputs[str(p)] = sha(p)
    log_cache = ROOT/'validation/results/recursive_log_proba/debug/report.json'
    if log_cache.exists(): inputs[str(log_cache)] = sha(log_cache)
    else: log_cache = None
    report = dict(status='running', workspace=str(work), inputs=inputs, artifacts={}, binaries=dict(package['binaries']), profiles={}, optimized_modules=MODULES)
    report['artifacts'][str(archive)] = sha(archive); report['artifacts'][str(shim)] = sha(shim)
    for path in mods.values(): report['artifacts'][str(path)] = sha(path)
    def save(): (OUT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    def run(command, label, expected=0):
        with (OUT/(label+'.log')).open('w') as log:
            p = subprocess.run(list(map(str, command)), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != expected:
            report.update(status='failed', failure_log=str(OUT/(label+'.log'))); save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
    def record(exe): report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size); save()
    reference_cache = OUT/'reference/report.json'
    for profile in ['checked', 'optimized']:
        folder = work/profile; folder.mkdir(exist_ok=True)
        current = dict(status='running', tests=[], guards=[]); report['profiles'][profile] = current; save()
        objects = []
        flags = ['-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface', '-I'+str(folder),
                 *['-I'+str(p) for p in includes], '-J'+str(folder)]
        checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
        if profile == 'optimized':
            print('Compiling scoped optimized classifier-selector modules', flush=True)
            for name in MODULES:
                obj = folder/(name+'.o')
                run([FC, *flags, '-O3', *checked, '-c', ROOT/'src'/(name+'.f90'), '-o', obj], profile+'_'+name)
                assert sha(folder/(name+'.mod')) == sha(mods[name]), name
                objects.append(obj); report['artifacts'][str(obj)] = sha(obj)
        programs = TESTS+DRIVERS if profile == 'optimized' else DRIVERS
        for name in programs:
            source = ROOT/('test' if name in TESTS else 'app')/(name+'.f90'); exe = folder/(name+'.exe')
            run([FC, *flags, *checked, source, *objects, archive, shim, '-static-libgfortran', '-Wl,--wrap=setlocale', '-Wl,--strip-debug', '-o', exe], profile+'_'+name+'_build')
            record(exe)
            if name in TESTS:
                run([exe], profile+'_'+name); current['tests'].append(name); save()
        if profile == 'checked':
            current['tests'] = package['tests']; current['guards'] = package['guards']
        else:
            guards = dict(unfitted='RFE is not fitted', length='X and y sample counts differ', empty_target='X must be nonempty',
                          classifier='Pipeline classifier matrix targets must be integral', bad_weight='RFE sample_weight count mismatch',
                          cv_weight='RFECV scoring weight count mismatch', scorer='matrix regression requires a regression scorer',
                          max_error='regression scorer does not support multioutput targets', bad_cv='invalid KFold n_splits',
                          mt_score_weight='Source multi-task scoring metadata has invalid check_input requests',
                          mt_cv_score_weight='Source multi-task scoring metadata has invalid check_input requests')
            class_guards = dict(unfitted='RFE has no fitted classifier', fractional='classifier matrix targets must be integral',
                                shape='X and y sample counts differ', unsupported_response='classifier lacks requested response method',
                                bad_query='RFE feature count mismatch', bad_weight='RFE sample_weight count mismatch')
            for binary, cases in [(folder/'test_recursive_class_matrix.exe', class_guards), (folder/'test_recursive_matrix.exe', guards),
                                  (folder/'test_recursive_composition.exe', dict(no_target='requires a vector or matrix target', matrix_target='X and y sample counts differ'))]:
                for case, message in cases.items():
                    p = subprocess.run([str(binary), case], env=env, capture_output=True, text=True)
                    text = p.stdout+p.stderr; (OUT/(profile+'_'+binary.stem+'_'+case+'.log')).write_text(text)
                    assert p.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text, (case, text)
                    current['guards'].append(dict(binary=binary.name, case=case)); save()
        matrix_exe = folder/(DRIVERS[0]+'.exe')
        if profile == 'checked' and args.reuse_reference:
            reference = read(reference_cache)
            assert reference['executable_sha256'] == sha(matrix_exe), 'Reference reuse requires identical checked binary'
        else:
            command = [sys.executable, ROOT/'validation/compare_recursive_class_matrix.py', '--executable', matrix_exe,
                       '--results-dir', OUT/('reference' if profile == 'checked' else 'optimized_reference')]
            if profile == 'optimized': command += ['--reference-cache', reference_cache]
            elif args.reference_cache: command += ['--reference-cache',args.reference_cache]
            run(command, profile+'_reference')
        path = reference_cache if profile == 'checked' else OUT/'optimized_reference/report.json'
        reference = read(path)
        assert reference['status'] == 'passed' and len(reference['cases']) == 710 and not reference['failures']
        assert reference['generator_sha256'] == sha(ROOT/'validation/compare_recursive_class_matrix.py')
        assert reference['driver_sha256'] == sha(ROOT/'app/reference_recursive_class_matrix_driver.f90')
        for source, h in reference['source_hashes'].items(): assert sha(source) == h; inputs[source] = h
        for case in reference['cases']:
            assert sha(path.parent/(case['case']+'.txt')) == case['input_sha256']
            if case['accepted']: assert sha(path.parent/(case['case']+'_actual.txt')) == case['actual_sha256']
        current.update(matrix_cases=710, matching_rejections=len(reference['matching_rejections']), reference_sha256=sha(path)); save()
        regression_cache = ROOT/'validation/results/recursive_matrix/reference/report.json'
        regression_dir = OUT/(profile+'_regression')
        command = [sys.executable, ROOT/'validation/compare_recursive_matrix.py', '--executable', folder/(DRIVERS[1]+'.exe'),
                   '--results-dir', regression_dir]
        if regression_cache.exists():
            command += ['--reference-cache', regression_cache]
        run(command, profile+'_regression')
        regression = read(regression_dir/'report.json')
        assert regression['status'] == 'passed' and len(regression['cases']) == 852 and not regression['failures']
        current.update(regression_cases=852, regression_report_sha256=sha(regression_dir/'report.json')); save()
        logs_dir = OUT/(profile+'_log_proba')
        command = [sys.executable, ROOT/'validation/compare_recursive_log_proba.py', '--executable', folder/(DRIVERS[2]+'.exe'),
                   '--results-dir', logs_dir]
        if log_cache is not None: command += ['--reference-cache', log_cache]
        run(command, profile+'_log_proba')
        logs = read(logs_dir/'report.json'); assert logs['status'] == 'passed' and len(logs['cases']) == 112
        if profile == 'checked': log_cache = logs_dir/'report.json'; inputs[str(log_cache)] = sha(log_cache)
        current.update(status='passed', log_response_cases=112, log_response_report_sha256=sha(logs_dir/'report.json')); save()
        print(profile+': seven suites, nineteen guards, 710 classifier configurations and 112 retained log-response cases PASS', flush=True)
    # Keep the original None-scorer metadata failures explicit and immutable.
    historical = OUT/'initial_default_metadata_source/report.json'
    if historical.exists():
        initial = read(historical)
        assert initial['source_calls'] == 828 and initial['status'] == 'source_generated'
        assert sha(OUT/'initial_default_metadata_generator.py') == initial['generator_sha256']
        assert sha(OUT/'initial_default_metadata_driver.f90') == initial['driver_sha256']
        report['retained_initial_source_corpus'] = dict(cases=828, sha256=sha(historical))
    case = dict(next(c for c in fixtures() if c['case'] == '7_base_0_2_0_1_1'))
    case['scoring'] = 'auto'
    source_probe = source_case(case)
    assert not source_probe['accepted'] and 'cv_sample_weight' in source_probe['raw_rejection']['message']
    data = OUT/'default_metadata_probe.txt'; write_input(case, data)
    (OUT/'source_metadata_probe.json').write_text(json.dumps(source_probe, indent=2)+'\n')
    probe = OUT/'default_metadata_probe_actual.txt'
    run([work/'checked'/(DRIVERS[0]+'.exe'), data, probe], 'default_metadata_probe')
    report['retained_metadata_difference'] = dict(source_rejection=source_probe['raw_rejection'], native_typed_route='accepts explicit cv_sample_weight; general Python metadata routing remains unbound', native_output_sha256=sha(probe))
    # A deliberately corrupted cache must fail before native execution.
    bad = read(reference_cache); bad['cases'][0]['input_sha256'] = '0'*64
    bad_path = work/'altered_cache.json'; bad_path.write_text(json.dumps(bad))
    guard_dir = work/'cache_guard'
    run([sys.executable, ROOT/'validation/compare_recursive_class_matrix.py', '--executable', work/'checked'/(DRIVERS[0]+'.exe'),
         '--results-dir', guard_dir, '--reference-cache', bad_path], 'cache_guard', expected=1)
    assert 'cache input mismatch' in (OUT/'cache_guard.log').read_text()
    assert not list(guard_dir.glob('*_actual.txt'))
    report['cache_negative_control'] = 'altered fixture hash rejected before native execution'
    assert all(sha(p) == h for p, h in inputs.items())
    assert all(sha(p) == h for p, h in report['artifacts'].items())
    assert all(sha(p) == item['sha256'] for p, item in report['binaries'].items())
    evidence = [p for p in OUT.rglob('*') if p.is_file() and p.name != 'report.json']
    # Include nested comparison reports; only the top-level mutable report is excluded.
    evidence += [p for p in OUT.rglob('report.json') if p != OUT/'report.json']
    report['evidence'] = {str(p):sha(p) for p in evidence}; save()
    for p in [work, *work.parents, *work.rglob('*')]:
        assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, str(p)
    removed = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    literal = str(work).replace("'", "''")
    subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', "Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"], check=True)
    assert not work.exists() and all(sha(p) == h for p, h in report['evidence'].items())
    report.update(status='passed_with_retained_metadata_difference', workspace_removed=True, removed_logical_bytes=removed, post_cleanup_hash_audit='passed'); save()
    print('Temporary workspace removed; retained reference/evidence hash audit PASS', flush=True)

if __name__ == '__main__': main()
