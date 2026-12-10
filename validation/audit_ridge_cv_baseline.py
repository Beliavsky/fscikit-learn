"""Run every original baseline group, retaining strict source differences.

Compare with an independently compiled pre-change dependency snapshot so an
existing numerical discrepancy is never silently relabeled as a pass.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import numpy as np
import sklearn
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances
from compare_sklearn import reference


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--legacy', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--historical-report', type=Path,
                        help='Preserve an explicit comparison with the former normalized oracle.')
    args = parser.parse_args()
    folder = args.report.parent/(args.report.stem+'_data')
    folder.mkdir(exist_ok=True)
    checks, differences, regressions, artifacts = [], [], [], {}
    oracle_checks, corrections = [], []
    historical = None
    if args.historical_report:
        historical = json.loads(args.historical_report.read_text())
        for path, value in historical['artifacts'].items():
            assert sha(path) == value, path
    for seed, classes in [(7, 2), (42, 3), (2026, 4)]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(80, 5)) @ rng.normal(size=(5, 5))
        y = x @ rng.normal(size=5) + 2 + rng.normal(size=80)*.3
        logits = x @ rng.normal(size=(5, classes)) + rng.normal(size=(80, classes))
        labels = np.argmax(logits, axis=1)*3-2
        data = folder/f'input_{seed}.txt'
        with data.open('w') as f:
            f.write(f'{len(x)} {x.shape[1]}\n')
            np.savetxt(f, np.column_stack([x, y, labels]), fmt='%.17g')
        native = {}
        for name, executable in [('new', args.executable), ('old', args.legacy)]:
            output = folder/f'{name}_{seed}.txt'
            subprocess.run([str(executable.resolve()), str(data.resolve()), str(output.resolve())], check=True)
            values = {}
            for line in output.read_text().splitlines():
                key, *numbers = line.split()
                values[key] = np.array(numbers, dtype=float)
            native[name] = values
            artifacts[str(output.resolve())] = sha(output)
        expected = reference(x, y, labels)
        raw_euclidean = euclidean_distances(x[:7], x[:9])
        assert np.array_equal(expected['euclidean'], raw_euclidean, equal_nan=True), 'Euclidean oracle was modified after sklearn returned it'
        raw_flat = raw_euclidean.ravel(order='F')
        oracle_checks.append(dict(seed=seed, exact_raw_source=True,
                                  raw_diagonal=np.diag(raw_euclidean).tolist(),
                                  native_exact_raw_source=bool(np.array_equal(native['new']['euclidean'], raw_flat, equal_nan=True))))
        if historical is not None:
            prior = [x for x in historical['strict_source_differences'] if x['seed'] == seed and x['api'] == 'euclidean']
            assert len(prior) == 1
            prior = prior[0]
            assert np.array_equal(native['new']['euclidean'], prior['actual'], equal_nan=True)
            assert np.array_equal(native['old']['euclidean'], prior['old'], equal_nan=True)
            assert not np.array_equal(prior['expected'], raw_flat, equal_nan=True)
            assert np.array_equal(native['new']['euclidean'], raw_flat, equal_nan=True)
            corrections.append(dict(seed=seed, api='euclidean', reason='Removed historical post-call diagonal normalization',
                                    historical_expected=prior['expected'], raw_source=raw_flat.tolist(),
                                    native=prior['actual'], native_unchanged=True, raw_source_exact=True))
        assert native['new'].keys() == native['old'].keys() == expected.keys()
        source_file = folder/f'source_{seed}.json'
        source_file.write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}, indent=2)+'\n')
        for api, values in expected.items():
            want = np.asarray(values).ravel(order='F')
            old, got = native['old'][api], native['new'][api]
            exact = np.array_equal(got, old, equal_nan=True)
            if not exact:
                regressions.append(dict(seed=seed, api=api, old=old.tolist(), new=got.tolist()))
            if api in ['ward', 'dbscan', 'kmeans_labels']:
                passed = adjusted_rand_score(want, got) == 1
                old_passed = adjusted_rand_score(want, old) == 1
                if api == 'dbscan':
                    passed = passed and np.array_equal(got == -1, want == -1)
                    old_passed = old_passed and np.array_equal(old == -1, want == -1)
            else:
                tolerance = 3.e-7 if api == 'logistic' else 3.e-8
                passed = np.allclose(got, want, atol=tolerance, rtol=tolerance, equal_nan=True)
                old_passed = np.allclose(old, want, atol=tolerance, rtol=tolerance, equal_nan=True)
            checks.append(dict(seed=seed, api=api, passed=bool(passed), old_passed=bool(old_passed), unchanged=exact))
            if not passed:
                differences.append(dict(seed=seed, api=api, actual=got.tolist(), expected=want.tolist(),
                                        old=old.tolist(), unchanged=exact))
        artifacts[str(data.resolve())] = sha(data)
        artifacts[str(source_file.resolve())] = sha(source_file)
    report = dict(checks=checks, strict_source_differences=differences, old_new_differences=regressions,
                  legacy_sha256=sha(args.legacy), new_sha256=sha(args.executable), artifacts=artifacts,
                  oracle_policy='raw_sklearn', sklearn=sklearn.__version__, oracle_checks=oracle_checks,
                  oracle_corrections=corrections,
                  historical_report_sha256=sha(args.historical_report) if args.historical_report else None,
                  validator_sha256=sha(__file__),
                  reference_sha256=sha(Path(__file__).with_name('compare_sklearn.py')))
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(len(checks), 'baseline groups,', len(differences), 'strict source differences,',
          len(regressions), 'changed old/new outputs')
    assert not regressions, 'baseline numerical output changed'
    assert all(c['passed'] == c['old_passed'] for c in checks)


if __name__ == '__main__':
    main()
