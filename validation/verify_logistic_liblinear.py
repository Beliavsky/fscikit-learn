"""Verify LIBLINEAR evidence and plan cleanup of task-owned executables.

No files are deleted here. Strict duplicate-C and retained solver differences
are recorded explicitly; artifact verification does not assert universal parity.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--directory', type=Path, required=True)
    ap.add_argument('--after-cleanup', action='store_true')
    a = ap.parse_args()
    root, out = Path(__file__).resolve().parents[1], a.directory.resolve()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load = lambda name: json.loads((out/name).read_text())
    plan = load('cleanup_plan.json') if a.after_cleanup else None
    removed = {str(Path(t['path']).resolve()): t['sha256'] for t in plan['files']} if plan else {}

    def check(path, expected):
        path = Path(path).resolve()
        if str(path) in removed:
            assert removed[str(path)] == expected and not path.exists(), path
        else:
            assert sha(path) == expected, path

    reports, binaries, summaries = {}, {}, {}

    def remember(path):
        path = Path(path).resolve()
        reports[str(path)] = sha(path)
        return json.loads(path.read_text())

    counts = dict(kernel=360, l2_estimators=324, l1_estimators=324, dual_estimators=324,
        l2_cv=288, l1_cv=288, dual_cv=288, retained_lbfgs=156, retained_cg=228,
        retained_wolfe=8, retained_warm=111)
    expected_failures = {key: [] for key in counts}
    expected_failures.update(l1_cv=[269], retained_lbfgs=[147])
    for profile in ['checked', 'optimized']:
        data = remember(out/(profile+'.json'))
        assert len(data['native']) == 46 and all(t['returncode'] == 0 for t in data['native'])
        assert not data['strict_parity']
        for key in ['inputs_sha256', 'objects_sha256']:
            for path, expected in data[key].items():
                check(path, expected)
        for item in data['binaries'].values():
            check(item['path'], item['sha256']); binaries[item['path']] = item['sha256']
        for key, item in data['audits'].items():
            check(item['path'], item['sha256'])
            nested = remember(item['path'])
            if key == 'wide_memory':
                assert nested['passed'] and nested['peak_working_set_bytes'] < nested['dense_design_bytes']
                check(data['binaries']['test_logistic_liblinear_wide']['path'], nested['executable_sha256'])
                memory_peak = nested['peak_working_set_bytes']
            else:
                assert nested['configurations'] == counts[key]
                assert nested['failures'] == expected_failures[key], (profile, key, nested['failures'])
                if key.endswith('_estimators'):
                    assert nested['paired_rejections'] == 108
                if key == 'retained_warm':
                    assert nested['successful_fits'] == 331 and nested['paired_rejections'] == 11
            for path, expected in nested.get('inputs_sha256', {}).items():
                check(path, expected)
        filtered = remember(out/(profile+'_filter.json'))
        assert filtered['configurations'] == 180 and not filtered['failures']
        for path, expected in filtered['inputs_sha256'].items():
            check(path, expected)
        diagnostic = remember(out/(profile+'_l1_cv_diagnostics.json'))
        assert diagnostic['diagnostics_verified'] and diagnostic['strict_failures_retained'] == [269]
        check(diagnostic['report'], diagnostic['report_sha256'])
        assert len(diagnostic['records']) == 1 and diagnostic['records'][0]['selected_C_identical']
        summaries[profile] = dict(native_programs=46, new_configurations=2196,
            positive_filter_cases=180, retained_configurations=503,
            strict_duplicate_C_index_case=269, retained_lbfgs_iteration_case=147,
            wide_sparse_peak_bytes=memory_peak)
    package = remember(out/'package.json')
    assert package['passed'] and package['returncode'] == 0
    for path, expected in package['inputs_sha256'].items():
        check(path, expected)
    check(out/'package.log', package['log_sha256'])
    consumer = Path(package['workspace'])
    check(consumer/'app/main.f90', package['example_copy_sha256'])
    check(consumer/'fpm.toml', package['manifest_sha256'])
    for path, expected in package['binaries_sha256'].items():
        check(path, expected); binaries[path] = expected
    snapshot = remember(out/'snapshot.json')
    for original, item in snapshot.items():
        check(original, item['sha256']); check(item['copy'], item['sha256'])
    symbols = remember(out/'package_symbols.json')
    assert symbols['verified'] and len(symbols['required_symbols']) == 6
    archives = [item['copy'] for item in snapshot.values() if item['copy'].endswith('dependency.a')]
    assert len(archives) == 1
    check(archives[0], symbols['archive_sha256'])
    retained = remember(out/'retained_modules.json')
    assert retained['baseline'] == '07c859a'
    for name, item in retained['modules'].items():
        assert item['reconstructed_equals_baseline']
        check(root/'src'/name, item['source_sha256'])
    extras = [Path(__file__), *[root/'validation'/name for name in
        ['compare_logistic_liblinear_filter.py', 'check_logistic_liblinear_retained.py', 'diagnose_logistic_liblinear_cv.py']]]
    extra_hashes = {str(p): sha(p) for p in extras}
    if a.after_cleanup:
        previous = load('verification.json')
        assert previous['reports_sha256'] == reports and previous['extra_sources_sha256'] == extra_hashes
        for path, expected in previous['reports_sha256'].items():
            check(path, expected)
        result = dict(verified=True, all_planned_paths_absent=True, removed_files=len(removed),
            removed_bytes=sum(t['bytes'] for t in plan['files']), free_bytes=shutil.disk_usage(out).free,
            verification_sha256=sha(out/'verification.json'), plan_sha256=sha(out/'cleanup_plan.json'),
            source_object_report_snapshot_hashes_verified=True)
        (out/'cleanup.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result))
        return
    roots = [Path((out/name).read_text().strip()).resolve() for name in
        ['workspace.txt', 'checked_workspace.txt', 'optimized_workspace.txt']]+[consumer.resolve()]
    temporary = Path(os.environ['TEMP']).resolve()
    files = []
    for workspace in roots:
        assert workspace.is_relative_to(temporary) and workspace.name.startswith('fsklearn-logistic-liblinear-')
        for path in workspace.rglob('*.exe'):
            resolved = path.resolve()
            assert resolved.is_relative_to(workspace) and not path.is_symlink()
            files.append(dict(path=str(resolved), bytes=path.stat().st_size, sha256=sha(path)))
    assert len({t['path'] for t in files}) == len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str, roots)), files=files), indent=2)+'\n')
    result = dict(artifact_verification_complete=True, strict_numerical_parity=False,
        overall_sklearn_translation_complete=False, implementation='0f74ae7', profiles=summaries,
        reports_sha256=reports, binaries_sha256=binaries, extra_sources_sha256=extra_hashes)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(artifact_verification_complete=True, cleanup_files=len(files), cleanup_bytes=sum(t['bytes'] for t in files))))


if __name__ == '__main__':
    main()
