"""Three binary logistic kernels against pinned sklearn LIBLINEAR train_wrap.

Uses the same explicit backend seed, class grouping, raw CSR storage and
regularized synthetic bias as the private Source entry point.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.svm import _liblinear


def raw_matrix(x):
    values, indices, indptr = [], [], [0]
    for i, row in enumerate(x):
        for j in range(len(row)-1, -1, -1):
            if row[j] != 0:
                values.extend([1.25*row[j], -.25*row[j]]); indices.extend([j, j])
            elif (i+j+2) % 3 == 0:
                values.append(0.); indices.append(j)
        indptr.append(len(values))
    return csr_matrix((np.array(values), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)), shape=x.shape)


def fixtures():
    for solver, p, storage, bias, cap, seed in itertools.product([0, 6, 7], [3, 11, 67], range(3), [-1., .7], [0, 2, 1000], [0, 17]):
        yield dict(solver=solver, p=p, storage=storage, bias=bias, cap=cap, seed=seed, kind='ordinary')
    for solver, storage, kind in itertools.product([0, 6, 7], range(3), ['zero', 'collinear', 'scaled', 'imbalanced']):
        yield dict(solver=solver, p=11, storage=storage, bias=3., cap=1000, seed=313, kind=kind)


def run(executable, report, start=0, limit=None):
    _liblinear.set_verbosity_wrap(0)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source = Path(_liblinear.__file__).parent/'src/liblinear'
    inputs = [executable, Path(__file__), Path(_liblinear.__file__), *[source/n for n in ['linear.cpp', 'tron.cpp', 'liblinear_helper.c']]]
    frozen = {str(p): sha(p) for p in inputs}
    records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-liblinear-inputs-') as temporary:
        path = Path(temporary)/'input.txt'
        for number, c in enumerate(fixtures()):
            if number < start or limit is not None and number >= start+limit:
                continue
            n, p = 43, c['p']
            rng = np.random.RandomState(6134+p)
            x = rng.normal(size=(n, p)); x[abs(x) < .6] = 0
            y = np.where(rng.randint(0, 2, n), 1., -1.)
            y[:2] = [-1., 1.]
            cost = rng.uniform(.05, 2., n)
            if c['kind'] == 'zero':
                x[:] = 0
            if c['kind'] == 'collinear':
                x[:, 2] = x[:, 1]
            if c['kind'] == 'scaled':
                x *= 17
            if c['kind'] == 'imbalanced':
                y[:] = -1.; y[1] = 1.
            operand = x if c['storage'] == 0 else csr_matrix(x) if c['storage'] == 1 else raw_matrix(x)
            expected, iterations = _liblinear.train_wrap(operand, y, c['storage'] != 0, c['solver'], 1e-7,
                c['bias'], 1., np.array([], dtype=float), c['cap'], c['seed'], 0., cost)
            rows = [' '.join(map(str, [n, p, c['solver'], c['seed'], c['cap'], c['storage'], 1e-7, c['bias']]))]
            rows += [' '.join(format(v, '.17g') for v in row) for row in x]
            rows += [' '.join(map(str, y)), ' '.join(format(v, '.17g') for v in cost)]
            path.write_text('\n'.join(rows)+'\n')
            native = subprocess.run([str(executable), str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences, error = [], None
            if native.returncode:
                differences.append('execution')
            else:
                lines = native.stdout.splitlines()
                meta = list(map(int, lines[0].split())); actual = np.fromstring(lines[1], sep=' ')
                if meta[0] != iterations[0]:
                    differences.append('iterations')
                if bool(meta[1]) != bool(iterations[0] < c['cap']):
                    differences.append('status')
                if not np.allclose(actual, expected.ravel(), rtol=3e-7, atol=3e-9, equal_nan=True):
                    differences.append('coefficients')
                error = float(abs(actual-expected.ravel()).max())
            records.append(dict(case=number, config=c, differences=differences, maximum_coefficient_error=error,
                source_coef=expected.tolist(), source_iterations=iterations.tolist(), stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [r['case'] for r in records if r['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        inputs_sha256=frozen, records=records), indent=2)+'\n')
    print('LIBLINEAR logistic kernels:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report, a.start, a.limit))
