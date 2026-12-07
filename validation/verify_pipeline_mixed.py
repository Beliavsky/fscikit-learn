"""Audit Pipeline package, frozen profiles, Source stability and callback identities."""
from pathlib import Path
import argparse, gc, hashlib, json, subprocess
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def key(c): return json.dumps(c, sort_keys=True)
def oracle(r): return {k: r[k] for k in ['source', 'source_error', 'source_error_type'] if k in r}


def independent(records):
    # Reconstruct only the pure callback/passthrough chains. No sklearn/SciPy,
    # shared fixture routine, estimator dispatch, sparse slicing or stacking.
    count = 0; maximum = 0.
    def unpack(v):
        _, n, p, _ = v['shape']
        if not v['shape'][0]: return np.array(v['data']).reshape(n, p)
        out = np.zeros((n, p))
        for i in range(n):
            for k in range(v['indptr'][i]-1, v['indptr'][i+1]-1):
                out[i, v['indices'][k]-1] += v['data'][k]
        return out
    for r in records:
        c = r['config']
        if 'native' not in r or c['first'] not in (0, 1, 2) or c['second'] not in (0, 1, 2): continue
        rng = np.random.RandomState(61)
        x = rng.uniform(.1, 3, (12, 4)); q = rng.uniform(.1, 3, (3, 4))
        x[::3, ::2] = 0; q[::2, ::2] = 0
        expected = [x.copy(), q.copy()]
        storage = [c['input'], c['query']]
        for code in [c['first'], c['second']]:
            if code:
                expected = [v*(2 if code == 1 else 3) for v in expected]
                storage = [int(code == 2)]*2
        for i, (value, sparse) in enumerate(zip(expected, storage)):
            actual = r['native']['matrices'][i]
            assert actual['shape'][:3] == [sparse, *value.shape], c
            error = float(np.max(abs(unpack(actual)-value), initial=0)); maximum = max(maximum, error)
            assert np.allclose(unpack(actual), value, rtol=3e-14, atol=1e-15), c
        if c['inverse']:
            actual = unpack(r['native']['matrices'][2])
            assert np.allclose(actual, x, rtol=3e-14, atol=1e-15), c
        count += 1
    assert count > 500, count
    return dict(configurations=count, max_absolute_data_error=maximum,
                method='Independent seeded fixtures, callback arithmetic, storage transitions and CSR row-list expansion; pure callback/passthrough chains only')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--after-cleanup', action='store_true'); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; out = root/'validation/results/pipeline_mixed'
    if a.after_cleanup:
        from verify_column_mixed import after_cleanup
        after_cleanup(out, __file__); return
    audited = {}; binaries = {}
    def artifact(path, digest):
        path = str(Path(path).resolve())
        if path in audited: assert audited[path] == digest, path
        else: assert sha(path) == digest, path
        audited[path] = digest
    package = read(out/'package.json'); assert package['passed'] and package['returncode'] == 0
    for path, digest in package['inputs_sha256'].items(): artifact(path, digest)
    artifact(out/'package.log', package['log_sha256'])
    for path, digest in package['binaries_sha256'].items(): binaries[path] = digest; artifact(path, digest)
    snapshot = read(out/'snapshot.json'); assert len(snapshot) == 292
    for path, r in snapshot.items(): artifact(path, r['sha256']); artifact(r['copy'], r['sha256'])
    for path, r in read(out/'consumer_artifacts.json').items(): artifact(path, r['sha256']); artifact(r['copy'], r['sha256'])
    symbols = read(out/'package_symbols.json'); assert symbols['verified']; artifact(symbols['archive'], symbols['archive_sha256'])
    original = read(out/'preliminary.json')
    assert original['configurations'] == 3672 and original['accepted'] == 3084
    assert len(original['failures']) == 442 and all(f.get('rejection') for f in original['failures'])
    original_oracles = {key(r['config']): oracle(r) for r in original['records']}
    del original; gc.collect()
    expanded = read(out/'preliminary_v2.json'); assert not expanded['failures'] and expanded['configurations'] == 4008
    expanded_oracles = {key(r['config']): oracle(r) for r in expanded['records']}
    assert all(expanded_oracles[k] == v for k, v in original_oracles.items())
    del expanded; gc.collect()
    assert read(out/'profiles_terminal.json') == [dict(profile=p, returncode=0) for p in ['checked', 'optimized']]
    summary = {}
    for profile in ['checked', 'optimized']:
        data = read(out/(profile+'.json')); assert data['status'] == 'complete'
        for path, digest in data['inputs_sha256'].items(): artifact(path, digest)
        for path, digest in data['objects_sha256'].items(): artifact(path, digest)
        for r in data['binaries'].values(): binaries[r['path']] = r['sha256']; artifact(r['path'], r['sha256'])
        assert len(data['native']) == 12 and all(r['returncode'] == 0 for r in data['native'])
        assert len(data['guards']) == 5 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        memory = read(data['memory']['path']); artifact(data['memory']['path'], data['memory']['sha256'])
        assert memory['passed'] and memory['executable_sha256'] == data['binaries']['test_pipeline_mixed']['sha256']
        suites = {}; certificate = None
        for name, r in data['audits'].items():
            artifact(r['path'], r['sha256']); report = read(r['path'])
            if 'records' in report:
                assert not report['failures'], name
                for path, digest in report['inputs_sha256'].items(): artifact(path, digest)
                if name == 'pipeline_mixed':
                    assert {key(v['config']): oracle(v) for v in report['records']} == expanded_oracles
                    assert report['accepted'] == 3336 and report['rejected'] == 672
                    for v in report['records']:
                        if 'source_error' in v:
                            assert v['returncode'] and v['native_error_observed']
                            assert any(s in v['stdout'] for s in v['native_error_expected'])
                            assert not any(s in v['stderr'] for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
                    certificate = independent(report['records'])
                else:
                    baseline = read(root/'validation/results/column_mixed'/('checked_'+name+'.json'))
                    assert [oracle(v) for v in report['records']] == [oracle(v) for v in baseline['records']]
                    assert [v['config'] for v in report['records']] == [v['config'] for v in baseline['records']]
                    del baseline
                suites[name] = dict(configurations=report['configurations'])
            else:
                assert all(v['passed'] for v in report['checks'])
                suites[name] = dict(fixtures=report['fixtures'], groups=len(report['checks']))
            del report; gc.collect()
        assert certificate
        summary[profile] = dict(suites=suites, independent=certificate, peak_working_set_bytes=memory['peak_working_set_bytes'])
    diagnostics = read(out/'diagnostic_binaries.json')
    work = Path((out/'workspace.txt').read_text().strip()).resolve()
    assert {str(p.resolve()) for p in work.glob('*.exe')} == set(diagnostics)
    for path, r in diagnostics.items(): binaries[path] = r['sha256']; artifact(path, r['sha256'])
    changed = {'src/sklearn_feature_composition.f90', 'src/sklearn_transformer_protocol.f90', 'src/sklearn_pipeline.f90',
               'src/sklearn_matrix_classification.f90', 'src/sklearn_matrix_regression.f90',
               'src/sklearn_feature_storage.f90', 'src/sklearn_sparse_base_dispatch.f90'}
    unchanged = []; source_hashes = {}
    for path in subprocess.run(['git', 'ls-files', 'src'], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines():
        source_hashes[str((root/path).resolve())] = sha(root/path)
        if path in changed: continue
        old = subprocess.run(['git', 'show', '58dc52f:'+path], cwd=root, capture_output=True, check=True).stdout
        assert old.replace(b'\r\n', b'\n') == (root/path).read_bytes().replace(b'\r\n', b'\n'), path
        unchanged.append(path)
    assert len(unchanged) == 282, len(unchanged)
    evidence = {str(p.resolve()): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'verification.json'}
    (out/'verification.json').write_text(json.dumps(dict(passed=True, after_cleanup=False, profiles=summary,
        snapshot_files=292, baseline='58dc52f', unchanged_native_sources=unchanged, source_sha256=source_hashes,
        executables=binaries, executable_sizes={p: Path(p).stat().st_size for p in binaries},
        audited_artifacts_sha256=audited, evidence_sha256=evidence, verifier_sha256=sha(__file__)), indent=2)+'\n')
    print('Mixed Pipeline verification PASS', flush=True)


if __name__ == '__main__': main()
