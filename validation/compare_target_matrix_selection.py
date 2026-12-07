"""Matrix-target TransformedTargetRegressor model selection against sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_validate, cross_val_predict, GridSearchCV


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases():
    for seed, kind, k, weighted, transform in itertools.product([17, 61, 103], range(4), [1, 2, 3], range(2), range(2)):
        if kind == 3 and k > 1:
            continue  # Source SVR does not support joint multioutput targets.
        yield dict(seed=seed, kind=kind, k=k, weighted=weighted, transform=transform)


def fixture(c):
    rng = np.random.RandomState(c['seed'])
    x = rng.normal(size=(24, 4))
    y = x @ rng.normal(size=(4, c['k'])) + rng.normal(scale=.1, size=(24, c['k']))
    y = y * np.arange(1, c['k']+1) + np.arange(c['k'])*5
    weights = rng.uniform(.1, 2, 24); weights[::7] = 0
    return x, y, weights


def source(c, x, y, w):
    bases = [Ridge(alpha=.3), ElasticNet(alpha=.03, l1_ratio=.4, tol=1e-10, max_iter=2000, warm_start=True),
             LinearRegression(), SVR(C=1.3, gamma=.3, tol=1e-7)]
    kind = c['kind']; parameter = 'regressor__' + ('fit_intercept' if kind == 2 else 'C' if kind == 3 else 'alpha')
    values = [False, True] if kind == 2 else [.01, .07] if kind == 1 else [.2, .8]
    model = TransformedTargetRegressor(regressor=bases[kind], transformer=StandardScaler() if c['transform'] == 0 else MinMaxScaler())
    kw = dict(sample_weight=w) if c['weighted'] else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(x, 2*y+1, **kw)
        cv = cross_validate(model, x, y, cv=3, return_train_score=True, return_estimator=True, params=kw)
        mse = cross_validate(model, x, y, cv=3, scoring='neg_mean_squared_error', params=kw)
        oof = cross_val_predict(model, x, y, cv=3, params=kw)
        search = GridSearchCV(model, {parameter: values}, cv=3, scoring='neg_mean_squared_error', return_train_score=True).fit(x, y, **kw)
    splits = np.column_stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)])
    return [cv['test_score'], cv['train_score'], mse['test_score'], oof, splits,
            search.cv_results_['mean_test_score'], search.predict(x),
            np.array([search.best_index_+1, search.best_score_, search.score(x, y)]), model.predict(x)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True); ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]; records = []; failures = []
    names = ['r2', 'train_r2', 'mse', 'oof', 'search_splits', 'search_means', 'refit', 'selection_score', 'prototype']
    for c in cases():
        x, y, w = fixture(c)
        data = '\n'.join([f"24 4 {c['k']} {c['kind']} {c['weighted']} {c['transform']}",
                          ' '.join(map(repr, x.ravel(order='F').tolist())), ' '.join(map(repr, y.ravel(order='F').tolist())), ' '.join(map(repr, w.tolist()))])+'\n'
        p = subprocess.run([str(a.executable.resolve())], input=data, capture_output=True, text=True)
        expected = source(c, x, y, w)
        actual = [np.fromstring(line, sep=' ') for line in p.stdout.splitlines() if line.strip()]
        checks = []
        if p.returncode == 0 and len(actual) == len(expected):
            for name, got, want in zip(names, actual, expected):
                want = np.asarray(want).ravel(order='F')
                passed = got.shape == want.shape and np.allclose(got, want, rtol=2e-6, atol=2e-7)
                checks.append(dict(name=name, passed=bool(passed), actual=got.tolist(), expected=want.tolist()))
        passed = p.returncode == 0 and len(checks) == 9 and all(v['passed'] for v in checks)
        record = dict(case=c, passed=passed, returncode=p.returncode, stderr=p.stderr, checks=checks)
        records.append(record)
        if not passed:
            failures.append(record); print('FAIL', c, [v['name'] for v in checks if not v['passed']], p.stdout[:200], flush=True)
    inputs = [Path(__file__), root/'app/reference_target_matrix_selection_driver.f90', root/'src/sklearn_matrix_models.f90', a.executable,
              Path(sklearn.__file__).parent/'compose/_target.py', Path(sklearn.__file__).parent/'model_selection/_validation.py',
              Path(sklearn.__file__).parent/'model_selection/_search.py']
    result = dict(passed=not failures, sklearn_version=sklearn.__version__, configurations=len(records), groups=sum(len(v['checks']) for v in records),
                  failures=failures, records=records, inputs_sha256={str(p.resolve()): sha(p) for p in inputs})
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text(json.dumps(result, indent=2)+'\n')
    print('Target matrix selection:', len(records), 'configurations;', len(failures), 'failures', flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
