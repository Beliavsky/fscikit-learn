"""LIBLINEAR positive-sample filtering, missing effective classes and queries.

Source keeps original public class labels after its backend filters rows. Its
coefficient/probability widths can therefore be smaller than classes_. Preserve
and compare that behavior rather than silently relabeling the returned model.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import _liblinear


def run(executable, report):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn.linear_model._logistic as source
    frozen = {str(p): sha(p) for p in [executable, Path(__file__), Path(source.__file__), Path(_liblinear.__file__)]}
    records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-liblinear-filter-') as temporary:
        path = Path(temporary)/'input.txt'
        for k in [2, 3, 5]:
            for keep, variant, mode, negative, storage in itertools.product(sorted({1, k-1}), range(3), range(3), range(2), [0, 3]):
                n, p = 61, 5
                rng = np.random.RandomState(9292+k)
                x = rng.normal(size=(n, p)); query = rng.normal(size=(11, p))
                x[abs(x) < .6] = 0; query[abs(query) < .6] = 0
                classes = np.arange(k)*13-7; index = np.arange(n) % k; y = classes[index]
                weight = rng.uniform(.1, 2, n)
                weight[index < k-keep] = -.25 if negative else 0
                mapping = dict(zip(map(int, classes), np.linspace(.4, 2, k))) if mode == 2 else {}
                cw = 'balanced' if mode == 1 else mapping if mode == 2 else None
                penalty, dual = ('l1' if variant == 1 else 'l2'), variant == 2
                train = csr_matrix(x) if storage else x
                test = csr_matrix(query) if storage else query
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model = LogisticRegression(solver='liblinear', penalty=penalty, dual=dual,
                        random_state=17, C=.7, fit_intercept=True, intercept_scaling=3,
                        tol=1e-7, max_iter=1000, class_weight=cw).fit(train, y, sample_weight=weight)
                    z = model.decision_function(test)
                    if z.ndim == 1:
                        z = z[:, None]
                    probability = model.predict_proba(test); prediction = model.predict(test)
                rows = [' '.join(map(str, [n, p, 11, 1, storage, 1, mode, len(mapping), .7, 1e-7, 1000])), 'auto']
                rows += [' '.join(format(v, '.17g') for v in row) for row in x]
                rows += [' '.join(format(v, '.17g') for v in row) for row in query]
                rows += [' '.join(map(str, y)), ' '.join(format(v, '.17g') for v in weight)]
                if mapping:
                    rows += [' '.join(map(str, mapping)), ' '.join(format(v, '.17g') for v in mapping.values())]
                path.write_text('\n'.join(rows)+'\n')
                native = subprocess.run([str(executable), str(path), 'liblinear', penalty, str(dual).lower(), '17', '3'],
                    stdin=subprocess.DEVNULL, capture_output=True, text=True)
                differences, metrics = [], {}
                if native.returncode:
                    differences.append('execution')
                else:
                    lines = native.stdout.splitlines()
                    if not np.array_equal(np.fromstring(lines[2], sep=' ', dtype=int), model.n_iter_):
                        differences.append('iterations')
                    if not np.array_equal(np.fromstring(lines[3], sep=' ', dtype=int), model.classes_):
                        differences.append('classes')
                    for name, line, expected in [('coef', 4, model.coef_), ('bias', 5, model.intercept_),
                            ('decision', 6, z), ('probability', 7, probability), ('prediction', 8, prediction)]:
                        actual = np.fromstring(lines[line], sep=' ')
                        expected = np.asarray(expected).ravel(order='F')
                        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=3e-7, atol=3e-9, equal_nan=True):
                            differences.append(name)
                        metrics[name] = None if actual.shape != expected.shape else float(abs(actual-expected).max())
                records.append(dict(case=len(records), config=dict(k=k, keep=keep, penalty=penalty,
                    dual=dual, class_weight_mode=mode, negative=negative, storage=storage), differences=differences,
                    metrics=metrics, source_coefficient_shape=list(model.coef_.shape),
                    source_probability_shape=list(probability.shape), source_classes=model.classes_.tolist(),
                    source_iterations=model.n_iter_.tolist(), source_warnings=[str(w.message) for w in caught],
                    stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [r['case'] for r in records if r['differences']]
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        records=records, inputs_sha256=frozen), indent=2)+'\n')
    print('LIBLINEAR positive-sample filtering:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
