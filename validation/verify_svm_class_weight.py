"""Verify persistent SVM class-weight evidence and plan bounded, hash-checked EXE cleanup."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import io
import tarfile
import shutil
import subprocess
import numpy as np
from sklearn.svm import SVC, NuSVC, SVR, NuSVR, OneClassSVM


def classifier_certificate(c, v):
    """Rebuild kernel matrices, pair votes, score and dual constraints independently."""
    rng = np.random.RandomState(43)
    y = np.resize(np.array([11, -7, 4, 19])[:c['k']], 24)
    centers = rng.normal(size=(c['k'], 3))
    x = rng.normal(scale=.5, size=(24, 3))+centers[np.searchsorted(np.sort(np.unique(y)), y)]
    x[::3, 2] = 0
    query = rng.normal(size=(7, 3))
    weights = 1+np.arange(24)%2/10; weights[0] = 0
    if not c['weighted']: weights[:] = 1
    support = np.asarray(v['support'], int)
    original = np.flatnonzero(weights > 0)[support]
    classes = np.asarray(v['classes']); k = len(classes)
    assert np.array_equal(classes, np.unique(y)) and k == c['k']
    dual = np.asarray(v['dual']).reshape(k-1, len(support))
    bias = np.asarray(v['intercept'])
    if c['kind'] in [0, 2]:
        gram = np.exp(-.4*np.sum((query[:, None, :]-x[None, :, :])**2, axis=2))
        if c['kind'] == 2: gram += .01*(query.sum(axis=1)[:, None]-x.sum(axis=1)[None, :])
    else: gram = (.2*np.sum(query[:, None, :]*x[None, :, :], axis=2)+.7)**2
    coefs = []
    if k == 2:
        decision = (gram[:, support]@dual[0]+bias[0])[:, None]
        prediction = classes[(decision[:, 0] >= 0).astype(int)]
        coefs.append(dual[0])
    else:
        pair = 0; raw = []
        votes = np.zeros((7, k)); confidence = np.zeros_like(votes)
        libsvm_votes = np.zeros_like(votes)
        for a in range(k-1):
            for b in range(a+1, k):
                coef = np.zeros(len(support))
                mask = y[original] == classes[a]; coef[mask] = dual[b-1, mask]
                mask = y[original] == classes[b]; coef[mask] = dual[a, mask]
                coefs.append(coef)
                margin = gram[:, support]@coef+bias[pair]
                pair += 1; raw.append(margin)
                votes[:, a] += margin >= 0; votes[:, b] += margin < 0
                confidence[:, a] += margin; confidence[:, b] -= margin
                libsvm_votes[:, a] += margin > 0; libsvm_votes[:, b] += margin <= 0
        decision = np.asarray(raw).T if c['shape'] else votes+confidence/(3*(abs(confidence)+1))
        prediction = classes[np.argmax(libsvm_votes, axis=1)]
    for coef in coefs:
        assert abs(sum(coef)) <= 1e-10*max(1, sum(abs(coef)))
        if c['family'] == 0: assert np.all(abs(coef) <= 1.3*weights[original]+1e-10)
    assert np.allclose(decision, v['decision'], atol=3e-6, rtol=3e-6)
    assert np.array_equal(prediction, v['prediction'])
    query_weights = np.arange(1, 8)
    assert v['meta'][4] == sum(query_weights*(prediction == y[:7]))/sum(query_weights)
    assert v['meta'][0] == 0 and v['meta'][1] == 3
    if c['limit'] == 0: assert not np.any(v['iterations']) and v['meta'][2] == 1
    if c['limit'] == -1: assert v['meta'][2] == 0
    if c['probability']:
        probability = np.asarray(v['probability'])
        assert np.allclose(probability.sum(axis=1), 1, atol=1e-12, rtol=0)
        assert np.allclose(np.exp(v['log_probability']), probability, atol=3e-8, rtol=3e-8)
    return float(np.max(abs(decision-np.asarray(v['decision']))))


def expected_weights(c, y):
    classes, counts = np.unique(y, return_counts=True)
    mode = c['cw_mode']; expected = np.ones(len(classes))
    if mode == 1: expected = len(y)/(len(classes)*counts)
    elif mode in [2, 4]: expected = np.array([1+.3*(i+1) for i in range(len(classes))])
    elif mode == 3: expected[0] = 2.3
    elif mode == 6: expected[:] = 0
    elif mode == 7: expected[0] = 0
    elif mode == 8: expected[:] = -1
    elif mode == 9: expected[0] = -1
    elif mode == 10: expected[0] = np.nan
    elif mode == 11: expected[0] = np.inf
    elif mode == 14: expected[:] = np.nan
    elif mode == 15: expected[:] = np.inf
    elif mode == 16: expected[0] = np.nan; expected[1] = np.inf
    return expected

def weight_certificate(c, v):
    """Rebuild kernel matrices, pair votes, score and dual constraints independently."""
    rng = np.random.RandomState(43)
    pattern = [11, -7, -7] if c['k'] == 2 else [11, -7, -7, -7, 4, 19]
    y = np.resize(np.array(pattern), 36)
    centers = rng.normal(size=(c['k'], 3))
    x = rng.normal(scale=.5, size=(36, 3))+centers[np.searchsorted(np.sort(np.unique(y)), y)]
    x[::3, 2] = 0
    query = rng.normal(size=(7, 3))
    weights = 1+np.arange(36)%2/10; weights[0] = 0
    if not c['weighted']: weights[:] = 1
    support = np.asarray(v['support'], int)
    original = np.flatnonzero(weights > 0)[support]
    classes = np.asarray(v['classes']); k = len(classes)
    assert np.array_equal(classes, np.unique(y)) and k == c['k']
    expected = expected_weights(c, y)
    assert np.array_equal(v['class_weight'], expected, equal_nan=True)
    columns = original if c['storage'] < 2 else support
    dual = np.asarray(v['dual']).reshape(k-1, len(support))
    bias = np.asarray(v['intercept'])
    if c['kind'] in [0, 2]:
        gram = np.exp(-.4*np.sum((query[:, None, :]-x[None, :, :])**2, axis=2))
        if c['kind'] == 2: gram += .01*(query.sum(axis=1)[:, None]-x.sum(axis=1)[None, :])
    else: gram = (.2*np.sum(query[:, None, :]*x[None, :, :], axis=2)+.7)**2
    coefs = []
    if k == 2:
        decision = (gram[:, columns]@dual[0]+bias[0])[:, None]
        prediction = classes[(decision[:, 0] >= 0).astype(int)]
        coefs.append(dual[0])
    else:
        pair = 0; raw = []
        votes = np.zeros((7, k)); confidence = np.zeros_like(votes)
        libsvm_votes = np.zeros_like(votes)
        for a in range(k-1):
            for b in range(a+1, k):
                coef = np.zeros(len(support))
                mask = y[original] == classes[a]; coef[mask] = dual[b-1, mask]
                mask = y[original] == classes[b]; coef[mask] = dual[a, mask]
                coefs.append(coef)
                margin = gram[:, columns]@coef+bias[pair]
                pair += 1; raw.append(margin)
                votes[:, a] += margin >= 0; votes[:, b] += margin < 0
                confidence[:, a] += margin; confidence[:, b] -= margin
                libsvm_votes[:, a] += margin > 0; libsvm_votes[:, b] += margin <= 0
        decision = np.asarray(raw).T if c['shape'] else votes+confidence/(3*(abs(confidence)+1))
        prediction = classes[np.argmax(libsvm_votes, axis=1)]
    for coef in coefs:
        scale = max(1., float(np.max(abs(coef), initial=0)))
        assert abs(sum(coef/scale)) <= 1e-10
        if c['family'] == 0:
            capacity = 1.3*weights[original]*expected[np.searchsorted(classes, y[original])]
            bounded = np.isfinite(capacity) & (capacity >= 0)
            assert np.all(abs(coef[bounded]) <= capacity[bounded]+1e-10)
    assert np.allclose(decision, v['decision'], atol=3e-6, rtol=3e-6, equal_nan=True)
    assert np.array_equal(prediction, v['prediction'])
    query_weights = np.arange(1, 8)
    assert v['meta'][4] == sum(query_weights*(prediction == y[:7]))/sum(query_weights)
    assert v['meta'][0] == (.4 if c['storage'] < 2 else 0)
    assert v['meta'][1] == (36 if c['storage'] == 2 else 3)
    if c['limit'] == 0: assert not np.any(v['iterations']) and v['meta'][2] == 1
    if c['limit'] == -1: assert v['meta'][2] == 0
    if c['probability']:
        probability = np.asarray(v['probability'])
        if np.isfinite(probability).all():
            assert np.allclose(probability.sum(axis=1), 1, atol=1e-12, rtol=0)
        assert np.allclose(np.exp(v['log_probability']), probability, atol=3e-8, rtol=3e-8, equal_nan=True)
    native = np.asarray(v['decision']);finite = np.isfinite(decision) & np.isfinite(native)
    return float(np.max(abs(decision[finite]-native[finite]), initial=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-cleanup', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root/'validation/results/svm_class_weight'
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
    initial = report(root/'validation/results/svm_iteration_controls/checked_iterations.json')
    assert not initial['failures']
    diagnostic = report(root/'validation/results/callable_svm/diagnostic.json')
    assert diagnostic['configurations'] == 576 and not diagnostic['failures']
    classifier_diagnostic = report(root/'validation/results/callable_classifiers/diagnostic.json')
    assert classifier_diagnostic['configurations'] == 704 and not classifier_diagnostic['failures']
    weight_oracles = report(out/'diagnostic_oracles.json')
    assert len(weight_oracles['records']) == 7240
    provenance = report(out/'source_provenance.json')
    for path, digest in provenance['files_sha256'].items(): check(path, digest)
    summaries = {}
    expected_audits = {'weights', 'classifiers', 'callable', 'iterations', 'svr', 'nusvr', 'oneclass', 'svc_dense',
                       'svc_sparse', 'nu_dense', 'nu_sparse', 'svc_probability',
                       'nu_probability', 'nu_guards', 'svr_guards', 'nusvr_guards', 'one_guards'}
    for profile in ['checked', 'optimized']:
        data = report(out/(profile+'.json'))
        assert data['status'] == 'complete' and len(data['native']) == 25
        assert all(t['returncode'] == 0 for t in data['native'])
        assert len(data['guards']) == 8
        assert all(t['returncode'] != 0 and 'fscikit-learn:' in t['stdout']
                   and not any(s in t['stderr'] for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
                   for t in data['guards'])
        messages = dict(invalid_svc_mode='SVC class weight mode must be none or balanced',
                        invalid_nu_mode='NuSVC class weight mode must be none or balanced',
                        malformed='class weight map storage is incomplete',
                        duplicate='class weight map labels must be unique',
                        unknown='class weight map omits classes while containing unknown labels',
                        mixed_unknown='class weight map omits classes while containing unknown labels',
                        legacy_conflict='choose configured or explicit SVC class weights',
                        nonfinite_model='SVC dual coefficients or intercepts are not finite')
        assert {t['mode'] for t in data['guards']} == set(messages)
        for guard in data['guards']: assert messages[guard['mode']] in guard['stdout']
        for p, digest in data['inputs_sha256'].items(): check(p, digest)
        assert len(data['retained_objects']) == 6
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
            if name == 'weights':
                assert (r['configurations'], r['accepted'], r['rejected']) == (7240, 6720, 520)
                assert len(r['records']) == 7240 and not r['failures']
                assert r['rtol'] == r['atol'] == 3e-6
                assert r['probability_rtol'] == r['probability_atol'] == 3e-8
                assert r['versions'] == dict(sklearn='1.6.1', numpy='2.2.6', scipy='1.15.3')
                maximum = 0; certificates = 0; nonfinite_metadata = 0; ignored = 0
                def baseline_key(c):
                    return tuple(c[k] for k in ['family', 'storage', 'weighted', 'shrinking', 'k', 'probability', 'limit', 'shape'])
                bases = {baseline_key(t['config']):t for t in r['records'] if t['source'] is not None and t['config']['cw_mode'] == 0}
                for old, current in zip(weight_oracles['records'], r['records']):
                    assert old['config'] == current['config'] and old['source_error'] == current['source_error']
                    assert not current['differences']
                    if current['source_error'] is not None:
                        assert old['source'] is None and current['native_returncode'] != 0
                        assert 'fscikit-learn:' in current['stdout']
                        assert not any(t in current['stderr'] for t in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
                        continue
                    c, native, source = current['config'], current['native'], current['source']
                    for field, expected in source.items():
                        assert np.array_equal(old['source'][field], expected, equal_nan=True)
                        actual = native[field]
                        if field in ['classes', 'support', 'iterations', 'prediction', 'class_weight']:
                            assert np.array_equal(actual, expected, equal_nan=True)
                        elif field == 'meta':
                            assert np.array_equal(actual[:4], expected[:4])
                            assert np.isclose(actual[4], expected[4], rtol=3e-6, atol=3e-6)
                        else:
                            tolerance = 3e-8 if field in ['probability', 'log_probability', 'probA', 'probB'] else 3e-6
                            assert np.asarray(actual).shape == np.asarray(expected).shape
                            assert np.allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)
                    pattern = [11, -7, -7] if c['k'] == 2 else [11, -7, -7, -7, 4, 19]
                    expected = expected_weights(c, np.resize(pattern, 36))
                    assert np.array_equal(source['class_weight'], expected, equal_nan=True)
                    maximum = max(maximum, weight_certificate(c, native)); certificates += 1
                    nonfinite_metadata += not np.isfinite(expected).all()
                    if c['family'] == 1:
                        base = bases[baseline_key(c)]
                        for side in ['source', 'native']:
                            for field in current[side]:
                                if field != 'class_weight':
                                    assert np.array_equal(current[side][field], base[side][field], equal_nan=True)
                        ignored += 1
                assert certificates == 6720 and nonfinite_metadata == 2400 and ignored == 3600
                independent = report(out/(profile+'_independent.json'))
                assert independent['certificates'] == certificates and independent['maximum_reconstruction_error'] == maximum
                for path, digest in independent['inputs_sha256'].items(): check(path, digest)
                counts[name] = dict(configurations=7240, accepted=6720, rejected=520, independent_certificates=certificates,
                                    nonfinite_metadata_configurations=nonfinite_metadata, bit_identical_nu_ignored_weight_configurations=ignored,
                                    maximum_reconstruction_error=maximum)
            elif name == 'classifiers':
                assert r['configurations'] == 704 and len(r['records']) == 704 and not r['failures']
                assert r['rtol'] == r['atol'] == 3e-6
                assert r['probability_rtol'] == r['probability_atol'] == 3e-8
                assert r['versions'] == dict(sklearn='1.6.1', numpy='2.2.6', scipy='1.15.3')
                maximum = 0
                for old, current in zip(classifier_diagnostic['records'], r['records']):
                    assert old['config'] == current['config'] and old['source'] == current['source']
                    assert not current['differences']
                    for field, expected in current['source'].items():
                        actual = current['native'][field]
                        if field in ['classes', 'support', 'iterations', 'prediction']:
                            assert np.array_equal(actual, expected)
                        elif field == 'meta':
                            assert np.array_equal(actual[:4], expected[:4])
                            assert np.isclose(actual[4], expected[4], rtol=3e-6, atol=3e-6)
                        else:
                            tolerance = 3e-8 if field in ['probability', 'log_probability', 'probA', 'probB'] else 3e-6
                            assert np.asarray(actual).shape == np.asarray(expected).shape
                            assert np.allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)
                    maximum = max(maximum, classifier_certificate(current['config'], current['native']))
                counts[name] = dict(configurations=704, independent_certificates=704,
                                    asymmetric_configurations=sum(t['config']['kind'] == 2 for t in r['records']),
                                    maximum_reconstruction_error=maximum)
            elif name == 'callable':
                assert r['configurations'] == 576 and len(r['records']) == 576 and not r['failures']
                assert r['rtol'] == r['atol'] == 3e-6
                assert r['versions'] == dict(sklearn='1.6.1', numpy='2.2.6', scipy='1.15.3')
                maximum = 0
                for old, current in zip(diagnostic['records'], r['records']):
                    assert old['config'] == current['config'] and old['source'] == current['source']
                    assert not current['differences']
                    c, source, native = current['config'], current['source'], current['native']
                    for field in source:
                        if field in ['support', 'original'] or (field == 'prediction' and c['family'] == 2):
                            assert np.array_equal(source[field], native[field])
                        elif field == 'meta':
                            assert np.array_equal(source[field][:3], native[field][:3])
                            assert np.allclose(source[field][3:], native[field][3:], rtol=3e-6, atol=3e-6)
                        else:
                            assert np.asarray(source[field]).shape == np.asarray(native[field]).shape
                            assert np.allclose(source[field], native[field], rtol=3e-6, atol=3e-6)
                    # Reconstruct independently, including Source's compressed-column behavior.
                    rng = np.random.RandomState(43+c['seed'])
                    x = rng.normal(size=(24, 3)); x[::3, 2] = 0
                    query = rng.normal(size=(7, 3))
                    weights = 1+np.arange(24)%2/10; weights[[0, 7]] = 0
                    if not c['weighted']: weights[:] = 1
                    support = np.asarray(native['support'], int)
                    original = np.asarray(native['original'], int)
                    dual = np.asarray(native['dual']); meta = native['meta']
                    assert np.array_equal(original, np.flatnonzero(weights > 0)[support])
                    assert meta[2] == 0
                    capacities = (1 if c['family'] == 2 else 1.3)*weights[original]
                    assert np.all(abs(dual) <= capacities+1e-10)
                    if c['family'] == 2:
                        assert np.all(dual >= 0) and abs(sum(dual)-.2*sum(weights)) < 1e-10
                    else: assert abs(sum(dual)) < 1e-10
                    if c['kind'] == 0:
                        gram = np.exp(-.4*np.sum((query[:, None, :]-x[None, :, :])**2, axis=2))
                    else: gram = (.2*np.sum(query[:, None, :]*x[None, :, :], axis=2)+.7)**2
                    raw = gram[:, support]@dual; decision = raw+meta[3]
                    maximum = max(maximum, float(np.max(abs(decision-np.asarray(native['decision'])))))
                    assert np.allclose(decision, native['decision'], atol=3e-6, rtol=3e-6)
                    if c['family'] == 2:
                        assert np.allclose(raw, native['samples'], atol=3e-6, rtol=3e-6)
                        assert np.array_equal(np.where(decision > 0, 1, -1), native['prediction'])
                        assert meta[4] == -meta[3]
                    if c['limit'] == 0: assert meta[:2] == [0, 1]
                    if c['limit'] == -1: assert meta[1] == 0
                counts[name] = dict(configurations=576, independent_certificates=576, maximum_reconstruction_error=maximum)
            elif name == 'iterations':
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
                program = {'nu_guards':'test_nusvc', 'svr_guards':'test_svr_libsvm',
                           'nusvr_guards':'test_nusvr_libsvm', 'one_guards':'test_oneclass_libsvm'}[name]
                assert r['executable_sha256'] == data['binaries'][program]['sha256']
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
        memory_item = data['memory']; check(memory_item['path'], memory_item['sha256'])
        memory = report(memory_item['path'])
        assert memory['passed'] and memory['returncode'] == 0
        assert memory['dense_design_bytes'] == 14400000000
        assert 0 < memory['peak_working_set_bytes'] < memory['limit_bytes'] == 128*1024**2
        assert memory['executable_sha256'] == data['binaries']['test_svm_class_weight']['sha256']
        check(root/'validation/check_svm_class_weight_memory.py', memory['runner_sha256'])
        summaries[profile] = dict(native_tests=24, examples=1, guards=8, audits=counts,
                                  peak_working_set_bytes=memory['peak_working_set_bytes'])
    paths = subprocess.run(['git', 'ls-files', 'src'], cwd=root, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    archived = subprocess.run(['git', 'archive', '1ce037a', 'src'], cwd=root,
                              stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout
    changed = {'src/sklearn_nu_classification.f90', 'src/sklearn_svm.f90', 'src/sklearn_search_adapters.f90'}
    unchanged = {}
    with tarfile.open(fileobj=io.BytesIO(archived)) as baseline:
        members = {m.name: m for m in baseline.getmembers() if m.isfile()}
        assert set(members) == set(paths)
        for name in paths:
            if name in changed: continue
            original = baseline.extractfile(members[name]).read()
            assert (root/name).read_bytes().replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n'), name
            unchanged[str(root/name)] = sha(root/name)
    assert len(unchanged) == 283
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
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-svm-class-weight-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target = p.resolve()
            assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target), bytes=p.stat().st_size, sha256=sha(p)))
    assert len({t['path'] for t in files}) == len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str, roots)), files=files), indent=2)+'\n')
    result = dict(artifact_verification_complete=True, implementation='ed04425',
                  overall_sklearn_translation_complete=False, universal_numerical_parity=False,
                  profiles=summaries, missing_original_snapshot_files=missing_origins,
                  iteration_source_oracles_unchanged=True, callable_source_oracles_unchanged=True, classifier_source_oracles_unchanged=True, class_weight_source_oracles_unchanged=True,
                  verifier_sha256=sha(__file__), reports_sha256=reports,
                  unchanged_sources_sha256=unchanged)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Verified both profiles; cleanup planned:', len(files), 'executables,', sum(t['bytes'] for t in files), 'bytes')


if __name__ == '__main__': main()
