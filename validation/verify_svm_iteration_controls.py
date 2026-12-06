"""Verify SVM iteration evidence and plan bounded, hash-checked EXE cleanup."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import numpy as np
from sklearn.svm import SVC, NuSVC, SVR, NuSVR, OneClassSVM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-cleanup', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root/'validation/results/svm_iteration_controls'
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load = lambda p: json.loads(Path(p).read_text())
    reports = {}
    plan = load(out/'cleanup_plan.json') if args.after_cleanup else None
    removed = {r['path']: r for r in plan['files']} if plan else {}

    def check(path, digest):
        p = Path(path).resolve()
        if str(p) in removed:
            assert not p.exists() and removed[str(p)]['sha256'] == digest, str(p)
        else:
            assert sha(p) == digest, str(p)

    def report(path):
        p = Path(path).resolve()
        reports[str(p)] = sha(p)
        return load(p)

    package = report(out/'package.json')
    assert package['passed'] and package['returncode'] == 0
    for p, digest in package['inputs_sha256'].items(): check(p, digest)
    check(out/'package.log', package['log_sha256'])
    for p, digest in package['binaries_sha256'].items(): check(p, digest)
    snapshot = report(out/'snapshot.json')
    assert len(snapshot) == 289
    missing_origins = []
    for original, item in snapshot.items():
        check(item['copy'], item['sha256'])
        if Path(original).exists(): check(original, item['sha256'])
        else: missing_origins.append(original)
    consumer = report(out/'consumer_artifacts.json')
    assert len(consumer) == 3
    for original, item in consumer.items():
        check(item['copy'], item['sha256'])
        if Path(original).exists(): check(original, item['sha256'])
    assert sha(out/'consumer_manifest.toml') == package['manifest_sha256']
    assert sha(out/'consumer_main.f90') == package['example_copy_sha256']
    symbols = report(out/'package_symbols.json')
    assert symbols['verified'] and len(symbols['required_symbols']) == 5
    check(symbols['archive'], symbols['archive_sha256'])
    nm = Path('C:/Programs/Octave-11.1.0/mingw64/bin/nm.exe')
    result = subprocess.run([str(nm), symbols['archive']], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, check=True)
    assert all(s in result.stdout for s in symbols['required_symbols'])
    assert all(cls().max_iter == -1 for cls in [SVC, NuSVC, SVR, NuSVR, OneClassSVM])
    initial = report(out/'attempt1/diagnostic.json')
    assert len(initial['failures']) == 84
    summaries = {}
    expected_audits = {'iterations', 'svr', 'nusvr', 'oneclass', 'svc_dense',
                       'svc_sparse', 'nu_dense', 'nu_sparse', 'svc_probability',
                       'nu_probability', 'nu_guards', 'svr_guards', 'nusvr_guards', 'one_guards'}
    for profile in ['checked', 'optimized']:
        data = report(out/(profile+'.json'))
        assert data['status'] == 'complete' and len(data['native']) == 21
        assert all(t['returncode'] == 0 for t in data['native'])
        assert len(data['guards']) == 5
        assert all(t['returncode'] != 0 and 'fscikit-learn:' in t['stdout']
                   and not any(s in t['stderr'] for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
                   for t in data['guards'])
        for p, digest in data['inputs_sha256'].items(): check(p, digest)
        assert len(data['retained_objects']) == 8
        for original, item in data['retained_objects'].items():
            check(item['copy'], item['sha256'])
            if Path(original).exists(): check(original, item['sha256'])
            if Path(original).suffix == '.mod':
                assert item['sha256'] == sha(out/'deps_fresh'/Path(original).name)
        for p, digest in data['objects_sha256'].items():
            assert data['retained_objects'][p]['sha256'] == digest
        for item in data['binaries'].values(): check(item['path'], item['sha256'])
        assert set(data['audits']) == expected_audits
        counts = {}
        for name, item in data['audits'].items():
            assert item['returncode'] == 0
            check(item['path'], item['sha256'])
            r = report(item['path'])
            for key in ['inputs_sha256', 'hashes']:
                for p, digest in r.get(key, {}).items(): check(p, digest)
            if name == 'iterations':
                assert (r['configurations'], r['accepted'], r['rejected']) == (1056, 924, 132)
                assert not r['failures'] and r['rtol'] == r['atol'] == 3e-6
                assert r['versions'] == dict(sklearn='1.6.1', numpy='2.2.6', scipy='1.15.3')
                assert len(r['records']) == 1056
                zero = 0
                for old, current in zip(initial['records'], r['records']):
                    for field in ['case', 'config', 'source', 'source_error']:
                        assert old[field] == current[field], (current['case'], field)
                    assert not current['differences']
                    if current['source_error'] is not None:
                        assert current['native_returncode'] != 0
                        continue
                    source, native = current['source'], current['native']
                    for field in source:
                        if field in ['classes', 'support', 'iterations', 'meta'] or (field == 'prediction' and current['config']['family'] < 2):
                            assert np.array_equal(source[field], native[field]), (current['case'], field)
                        else:
                            assert np.allclose(source[field], native[field], rtol=3e-6, atol=3e-6, equal_nan=True)
                    if current['config']['limit'] == 0:
                        zero += 1
                        assert not np.any(source['iterations']) and source['meta'][2] == 1
                    if current['config']['limit'] == -1: assert source['meta'][2] == 0
                assert zero == 132
                counts[name] = dict(configurations=1056, accepted=924, rejected=132)
            elif name.endswith('_guards'):
                assert r['passed'] and all(t['passed'] for t in r['guards'])
                counts[name] = len(r['guards'])
            elif name.endswith('_probability'):
                assert not r['failures'] and r['rtol'] == r['atol'] == 3e-8
                assert r['configurations'] == (185 if name == 'svc_probability' else 524)
                counts[name] = r['configurations']
            else:
                assert r['strict_parity'] and not r['gaps'] and not r['iteration_disagreements']
                assert all(t['passed'] for t in r['checks'])
                certificates = [t for entry in r['certificates'] for t in (entry if isinstance(entry, list) else [entry])]
                assert all(t['passed'] for t in certificates)
                counts[name] = dict(cases=len(r['cases']), groups=len(r['checks']), certificates=len(certificates))
        summaries[profile] = dict(native_tests=20, examples=1, guards=5, audits=counts)
    paths = subprocess.run(['git', 'ls-files', 'src'], cwd=root, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    changed = {'src/sklearn_svm.f90', 'src/sklearn_nu_classification.f90',
               'src/sklearn_kernel_svm.f90', 'src/sklearn_libsvm_solver.f90'}
    unchanged = {}
    for name in paths:
        if name in changed: continue
        original = subprocess.run(['git', 'show', 'c192393:'+name], cwd=root,
                                  stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout
        assert (root/name).read_bytes().replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n'), name
        unchanged[str(root/name)] = sha(root/name)
    assert len(unchanged) == 282
    if args.after_cleanup:
        verified = load(out/'verification.json')
        assert verified['verifier_sha256'] == sha(__file__)
        for key in ['reports_sha256', 'unchanged_sources_sha256']:
            for p, digest in verified[key].items(): check(p, digest)
        assert all(not Path(p).exists() for p in removed)
        result = dict(all_planned_executables_removed=True, files=len(removed),
                      removed_bytes=sum(t['bytes'] for t in removed.values()),
                      retained_artifacts_verified=True, free_bytes=shutil.disk_usage(out).free)
        (out/'cleanup.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result)); return
    roots = [Path((out/'workspace.txt').read_text().strip()).resolve(), Path(package['workspace']).resolve()]
    temporary = Path(os.environ['TEMP']).resolve()
    files = []
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-svm-iterations-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target = p.resolve()
            assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target), bytes=p.stat().st_size, sha256=sha(p)))
    assert len({t['path'] for t in files}) == len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str, roots)), files=files), indent=2)+'\n')
    result = dict(artifact_verification_complete=True, implementation='30a3178',
                  overall_sklearn_translation_complete=False, universal_numerical_parity=False,
                  profiles=summaries, missing_original_snapshot_files=missing_origins,
                  initial_84_failures_resolved_with_unchanged_source_oracles=True,
                  verifier_sha256=sha(__file__), reports_sha256=reports,
                  unchanged_sources_sha256=unchanged)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Verified both profiles; cleanup planned:', len(files), 'executables,', sum(t['bytes'] for t in files), 'bytes')


if __name__ == '__main__': main()
