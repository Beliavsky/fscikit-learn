"""Source Pipeline(ARPACK TruncatedSVD, Ridge): dense candidate/fold tables."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    i = np.arange(1, 73.)[:, None]; j = np.arange(1, 7.)[None, :]
    x = j*(np.sin(.13*i*j)+.1*j*np.cos(.07*i)+.001*i*j)
    y = 2*x[:, 0]-x[:, 1]+.3*x[:, 2]+.01*np.sin(i[:, 0])
    reducer = TruncatedSVD(n_components=2, algorithm='arpack', random_state=7, tol=.001).fit(x)
    search = GridSearchCV(Pipeline([('reduce', reducer), ('model', Ridge(alpha=.3, solver='svd'))]),
        dict(reduce__n_components=[1, 2, 3], model__alpha=[.3, 2.], reduce__algorithm=['arpack']),
        cv=3, scoring='neg_mean_squared_error', return_train_score=True, error_score='raise').fit(x, y)
    p = subprocess.run([str(a.executable)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    errors, comparisons = [], []
    if p.returncode:
        errors.append('native execution')
    else:
        lines = iter(p.stdout.splitlines()); meta = np.fromstring(next(lines), sep=' ')
        if meta[0] != search.best_index_+1 or not np.isclose(meta[1], search.best_score_, rtol=3e-7, atol=3e-10):
            errors.append('best model')
        r = search.cv_results_
        expected = [np.column_stack([r[f'split{k}_test_score'] for k in range(3)]),
                    np.column_stack([r[f'split{k}_train_score'] for k in range(3)]),
                    r['mean_test_score'], r['rank_test_score'], search.predict(x)]
        for number, values in enumerate(expected):
            actual = np.fromstring(next(lines), sep=' '); values = values.ravel(order='F')
            equal = np.array_equal(actual, values) if number == 3 else (actual.shape == values.shape and np.allclose(actual, values, rtol=3e-7, atol=3e-10))
            comparisons.append(dict(field=number, actual=actual.tolist(), source=values.tolist(), passed=bool(equal)))
            if not equal:
                errors.append(f'CV/refit output {number}')
        if list(lines):
            errors.append('unexpected output')
    a.report.write_text(json.dumps(dict(passed=not errors, failures=errors, candidates=6, folds=3,
        comparisons=comparisons, source_best_index=int(search.best_index_), source_best_score=float(search.best_score_),
        stdout=p.stdout, stderr=p.stderr, executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    print('TruncatedSVD pipeline search:', errors, flush=True)
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
