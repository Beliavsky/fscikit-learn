"""Verify recorded Cholesky evidence and plan task-owned executable cleanup.

Artifact verification deliberately retains strict numerical differences. This
script neither deletes files nor claims complete sklearn numerical parity.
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
    out = a.directory.resolve()
    root = Path(__file__).resolve().parents[1]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load = lambda name: json.loads((out/name).read_text())
    plan = load('cleanup_plan.json') if a.after_cleanup else None
    removed = {str(Path(t['path']).resolve()): t['sha256'] for t in plan['files']} if plan else {}

    def check(path, expected):
        path = Path(path).resolve()
        if str(path) in removed:
            assert removed[str(path)] == expected
            assert not path.exists(), path
        else:
            assert sha(path) == expected, path

    reports, binaries, summary = {}, {}, {}

    def remember(path):
        path = Path(path).resolve()
        reports[str(path)] = sha(path)
        return json.loads(path.read_text())

    expected_failures = dict(core=[194, 200, 206, 212], symmetric=[], controls=[334, 335, 350, 351],
        warm=[], layouts=[182, 185, 188, 191, 194, 197, 361, 363, 365, 367, 369, 371],
        sparse_cv=[101, 125, 131, 204, 210], typed_cv=[13], automatic_cv=[])
    expected_counts = dict(core=252, symmetric=36, controls=381, warm=111,
        layouts=372, sparse_cv=252, typed_cv=40, automatic_cv=40)
    for profile in ['checked', 'optimized']:
        data = remember(out/(profile+'.json'))
        assert len(data['native']) == 43 and all(t['returncode'] == 0 for t in data['native'])
        assert not data['strict_parity']
        for key in ['inputs_sha256', 'objects_sha256']:
            for path, expected in data[key].items():
                check(path, expected)
        for item in data['binaries'].values():
            check(item['path'], item['sha256'])
            binaries[item['path']] = item['sha256']
        for key, item in data['audits'].items():
            check(item['path'], item['sha256'])
            nested = remember(item['path'])
            assert nested['configurations'] == expected_counts[key]
            assert nested['failures'] == expected_failures[key]
            for path, expected in nested.get('inputs_sha256', {}).items():
                check(path, expected)
            if key == 'core':
                assert nested['paired_rejections'] == 4
            if key == 'warm':
                assert nested['successful_fits'] == 331 and nested['paired_rejections'] == 11
        for key in ['lbfgs', 'cg', 'wolfe']:
            nested = remember(out/(profile+'_retained_'+key+'.json'))
            assert nested['configurations'] == {'lbfgs': 156, 'cg': 228, 'wolfe': 8}[key]
            assert nested['failures'] == ([147] if key == 'lbfgs' else [])
            for path, expected in nested.get('inputs_sha256', {}).items():
                check(path, expected)
        diagnostic_names = ['core', 'controls', 'layouts', 'sparse', 'typed'] if profile == 'checked' else ['core', 'controls', 'layouts', 'sparse_cv', 'typed_cv']
        for name in diagnostic_names:
            diagnostic = remember(out/(profile+'_'+name+'_diagnostics.json'))
            assert diagnostic['diagnostics_verified']
            check(diagnostic['report'], diagnostic['report_sha256'])
        memory = remember(out/('tall_sparse_memory.json' if profile == 'checked' else 'optimized_tall_sparse_memory.json'))
        assert memory['passed'] and memory['peak_working_set_bytes'] < memory['dense_design_bytes']
        memory_exe = Path((out/'workspace.txt').read_text().strip())/'tall_sparse.exe' if profile == 'checked' else Path((out/'optimized_workspace.txt').read_text().strip())/'tall_sparse.exe'
        check(memory_exe, memory['executable_sha256'])
        binaries[str(memory_exe)] = memory['executable_sha256']
        summary[profile] = dict(native_programs=43, source_configurations=sum(expected_counts.values()),
            strict_failures=expected_failures, retained_kernel_cases=392,
            tall_sparse_peak_bytes=memory['peak_working_set_bytes'])
    package = remember(out/'package.json')
    assert package['passed'] and package['returncode'] == 0
    for path, expected in package['inputs_sha256'].items():
        check(path, expected)
    check(out/'package.log', package['log_sha256'])
    consumer = Path(package['workspace'])
    check(consumer/'app/main.f90', package['example_copy_sha256'])
    check(consumer/'fpm.toml', package['manifest_sha256'])
    for path, expected in package['binaries_sha256'].items():
        check(path, expected)
        binaries[path] = expected
    snapshot = remember(out/'snapshot.json')
    for original, item in snapshot.items():
        check(original, item['sha256'])
        check(item['copy'], item['sha256'])
    retained = remember(out/'retained_modules.json')
    for name, item in retained['modules'].items():
        assert item['reconstructed_equals_baseline']
        check(root/'src'/name, item['source_sha256'])
    symbols = remember(out/'vendor_symbols.json')
    assert symbols['verified'] and len(symbols['defined_routines']) == 25
    for path, expected in symbols['objects_sha256'].items():
        check(path, expected)
    assert (out/'tall_sparse.f90').read_bytes() == (root/'test/test_logistic_newton_cholesky_sparse.f90').read_bytes()
    extra = [root/'test/test_logistic_newton_cholesky_sparse.f90', Path(__file__),
        *[root/'validation'/name for name in ['check_logistic_cholesky_memory.py',
          'check_logistic_cholesky_package.py', 'check_logistic_cholesky_retained.py',
          'diagnose_logistic_cholesky_controls.py', 'diagnose_logistic_cholesky_layouts.py']]]
    extra_hashes = {str(p): sha(p) for p in extra}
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
        assert workspace.is_relative_to(temporary) and workspace.name.startswith('fsklearn-logistic-newton-cholesky-')
        for path in workspace.rglob('*.exe'):
            resolved = path.resolve()
            assert resolved.is_relative_to(workspace) and not path.is_symlink()
            files.append(dict(path=str(resolved), bytes=path.stat().st_size, sha256=sha(path)))
    assert len({t['path'] for t in files}) == len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str, roots)), files=files), indent=2)+'\n')
    result = dict(artifact_verification_complete=True, strict_numerical_parity=False,
        zero_tolerance_path_parity_unresolved=True, overall_sklearn_translation_complete=False,
        implementation='e45d2b2', profiles=summary, reports_sha256=reports,
        binaries_sha256=binaries, extra_sources_sha256=extra_hashes)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(artifact_verification_complete=True, cleanup_files=len(files), cleanup_bytes=sum(t['bytes'] for t in files))))


if __name__ == '__main__':
    main()
