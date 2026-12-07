"""Audit CSR target wrappers, preserved Source expectations and native profiles."""
from pathlib import Path
import argparse, gc, hashlib, json, subprocess
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def canonical(value): return json.dumps(value, sort_keys=True, allow_nan=True)
def oracles(report):
    return [sha_text(canonical({k: r[k] for k in ['config', 'source', 'source_error', 'source_error_type'] if k in r})) for r in report['records']]
def sha_text(text): return hashlib.sha256(text.encode()).hexdigest()


def independent(records):
    counts = dict(configurations=0, inverse_outputs=0, weighted_scores=0, changed_width=0)
    maximum = 0.
    for r in records:
        if 'native' not in r: continue
        c = r['config']; n = 13 if c['seed'] == 17 else 23; k = c['k']
        rng = np.random.RandomState(c['seed'])
        x = rng.uniform(.1, 2, (n, 4)); q = rng.uniform(.1, 2, (3, 4))
        x[::3, ::2] = 0; q[::2, ::2] = 0
        y = np.exp(.7+.15*x[:, :k]+rng.normal(0, .03, (n, k)))
        weights = rng.uniform(.1, 2, n); weights[::7] = 0
        raw = np.array(r['native']['matrices'][0]['data']).reshape(r['native']['matrices'][0]['shape'])
        expected = raw.copy()
        if c['trans'] == 1: expected = raw*np.std(y, axis=0)+np.mean(y, axis=0)
        elif c['trans'] == 2: expected = (raw+2)/5*np.ptp(y, axis=0)+np.min(y, axis=0)
        elif c['trans'] == 3: expected = raw*np.max(abs(y), axis=0)
        elif c['trans'] == 4:
            expected = raw*(np.percentile(y, 75, axis=0)-np.percentile(y, 25, axis=0))+np.median(y, axis=0)
        elif c['trans'] == 5:
            refs = np.linspace(0, 1, 5); quantiles = np.percentile(y, refs*100, axis=0)
            expected = np.column_stack([np.interp(raw[:, j], refs, quantiles[:, j]) for j in range(k)])
        elif c['trans'] == 6: expected = np.exp(raw)
        elif c['trans'] == 7: expected = raw[:, :k]; counts['changed_width'] += 1
        predicted = np.array(r['native']['matrices'][1]['data']).reshape(r['native']['matrices'][1]['shape'])
        assert expected.shape == predicted.shape, c
        assert np.allclose(expected, predicted, rtol=3e-14, atol=1e-15), c
        maximum = max(maximum, float(np.max(abs(expected-predicted), initial=0)))
        train = np.array(r['native']['matrices'][2]['data']).reshape(n, k)
        scores = []
        for w in [np.ones(n), weights]:
            mean = np.sum(y*w[:, None], axis=0)/np.sum(w)
            sse = np.sum((y-train)**2*w[:, None], axis=0)
            sst = np.sum((y-mean)**2*w[:, None], axis=0)
            scores.append(float(np.mean(1-sse/sst)))
        assert np.allclose(scores, r['native']['scores'], rtol=3e-12, atol=1e-12), c
        assert r['native']['metadata'] == [c['rank'], k, 2*k if c['trans'] == 7 else k, 4, 1, 1], c
        counts['configurations'] += 1; counts['inverse_outputs'] += predicted.size; counts['weighted_scores'] += 1
    assert counts['configurations'] == 18432, counts
    return dict(counts=counts, max_absolute_inverse_error=maximum,
                method='Independent seeded target generation, analytic/percentile inverse maps and weighted multioutput R2; native raw regressor predictions are inputs, not independently recomputed leaf fits; no sklearn/SciPy APIs')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--after-cleanup', action='store_true'); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; out = root/'validation/results/target_csr'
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
    history = out/'attempt2'
    old_package = read(history/'package.json'); assert old_package['passed'] and old_package['returncode'] == 0
    for path, digest in old_package['inputs_sha256'].items():
        retained = history/'sklearn_compose.f90' if Path(path) == root/'src/sklearn_compose.f90' else Path(path)
        artifact(retained, digest)
    artifact(history/'package.log', old_package['log_sha256'])
    for path, digest in old_package['binaries_sha256'].items(): binaries[path] = digest; artifact(path, digest)
    old_snapshot = read(history/'snapshot.json'); assert len(old_snapshot) == 292
    for path, r in old_snapshot.items():
        artifact(path, r['sha256']); artifact(history/'deps_fresh'/Path(r['copy']).name, r['sha256'])
    for path, r in read(history/'consumer_artifacts.json').items():
        artifact(path, r['sha256']); artifact(history/Path(r['copy']).name, r['sha256'])
    first = read(out/'preliminary.json'); assert len(first['failures']) == 1728
    assert all('differences' not in v for v in first['failures'])
    for path, digest in first['inputs_sha256'].items():
        retained = history/Path(path).name if Path(path) in [root/'src/sklearn_compose.f90', root/'validation/compare_target_csr.py', root/'app/reference_target_csr_driver.f90'] else Path(path)
        artifact(retained, digest)
    del first; gc.collect()
    original = read(out/'preliminary_oracles.json'); expected = oracles(original); assert len(expected) == 20736
    del original; gc.collect()
    corrected = read(out/'diagnostic_corrected.json'); assert not corrected['failures'] and oracles(corrected) == expected
    independent(corrected['records']); del corrected; gc.collect()
    assert read(out/'profiles_terminal.json') == [dict(profile=p, returncode=0) for p in ['checked', 'optimized']]
    summary = {}
    for profile in ['checked', 'optimized']:
        data = read(out/(profile+'.json')); assert data['status'] == 'complete'
        for path, digest in data['inputs_sha256'].items(): artifact(path, digest)
        for path, digest in data['objects_sha256'].items(): artifact(path, digest)
        for r in data['binaries'].values(): binaries[r['path']] = r['sha256']; artifact(r['path'], r['sha256'])
        assert len(data['native']) == 9 and all(r['returncode'] == 0 for r in data['native'])
        assert len(data['guards']) == 9 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        memory = read(data['memory']['path']); artifact(data['memory']['path'], data['memory']['sha256'])
        assert memory['passed'] and memory['executable_sha256'] == data['binaries']['test_target_csr']['sha256']
        suites = {}; certificate = None
        for name, r in data['audits'].items():
            artifact(r['path'], r['sha256']); report = read(r['path'])
            if 'records' in report:
                assert not report['failures'], name
                for path, digest in report['inputs_sha256'].items(): artifact(path, digest)
                if name == 'target_csr':
                    assert oracles(report) == expected and report['accepted'] == 18432 and report['rejected'] == 2304
                    assert report['tolerances'] == dict(default=[3e-10, 1e-12], huber_glm=[3e-8, 3e-8], mlp=[2e-6, 2e-8])
                    origin = report['oracle_origin']; assert origin
                    artifact(origin['path'], origin['sha256']); artifact(origin['source_copy'], origin['source_copy_sha256'])
                    assert Path(origin['path']) == out/'preliminary_oracles.json'
                    assert Path(origin['source_copy']) == history/'compare_target_csr.py'
                    for path, digest in origin['verified_source_inputs'].items(): artifact(path, digest)
                    for v in report['records']:
                        if 'source_error' in v:
                            assert v['returncode'] and v['native_error_observed']
                            assert any(s in v['stdout'] for s in v['native_error_expected'])
                            assert not any(s in v['stderr'] for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
                    certificate = independent(report['records'])
                else:
                    baseline = read(root/'validation/results/pipeline_mixed/checked_pipeline_mixed.json')
                    assert oracles(report) == oracles(baseline); del baseline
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
    unchanged = []; source_hashes = {}
    for path in subprocess.run(['git', 'ls-files', 'src'], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines():
        source_hashes[str((root/path).resolve())] = sha(root/path)
        if path in ['src/sklearn_compose.f90', 'src/sklearn_pipeline.f90']: continue
        old = subprocess.run(['git', 'show', 'cc7abd5:'+path], cwd=root, capture_output=True, check=True).stdout
        assert old.replace(b'\r\n', b'\n') == (root/path).read_bytes().replace(b'\r\n', b'\n'), path
        unchanged.append(path)
    assert len(unchanged) == 287, len(unchanged)
    evidence = {str(p.resolve()): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'verification.json'}
    (out/'verification.json').write_text(json.dumps(dict(passed=True, after_cleanup=False, profiles=summary,
        snapshot_files=292, baseline='cc7abd5', unchanged_native_sources=unchanged, source_sha256=source_hashes,
        executables=binaries, executable_sizes={p: Path(p).stat().st_size for p in binaries},
        audited_artifacts_sha256=audited, evidence_sha256=evidence, verifier_sha256=sha(__file__)), indent=2)+'\n')
    print('CSR TransformedTargetRegressor verification PASS', flush=True)


if __name__ == '__main__': main()
