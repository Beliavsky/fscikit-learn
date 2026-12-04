"""Actual sklearn Pipeline(PCA(arpack), Ridge) grid tables and refit predictions."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--allow-spectral-diagnostics', action='store_true')
    a = ap.parse_args()
    from sklearn.model_selection import KFold
    results, failures, source_failures = [], [], []
    for separated in [True, False]:
        i = np.arange(1, 73.)[:, None]; j = np.arange(1, 7.)[None, :]
        x = np.sin(.13*i*j)+.1*j*np.cos(.07*i)+.001*i*j
        if separated:
            x *= j
        y = 2*x[:, 0]-x[:, 1]+.3*x[:, 2]+.01*np.sin(i[:, 0])
        reducer = PCA(n_components=2, svd_solver='arpack', random_state=7).fit(x)
        model = GridSearchCV(Pipeline([('reduce', reducer), ('model', Ridge(alpha=.3, solver='svd'))]),
            dict(reduce__n_components=[1, 2, 3], reduce__tol=[0., 1e-8], reduce__svd_solver=['arpack']),
            cv=3, scoring='neg_mean_squared_error', return_train_score=True, error_score='raise').fit(x, y)
        r = model.cv_results_
        expected = [np.column_stack([r[f'split{k}_test_score'] for k in range(3)]),
                    np.column_stack([r[f'split{k}_train_score'] for k in range(3)]),
                    r['mean_test_score'], r['rank_test_score'], model.predict(x)]
        p = subprocess.run([str(a.executable), *(['--well-separated'] if separated else [])],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        errors, differences, replay = [], [], []
        if p.returncode:
            errors.append('native execution')
        else:
            lines = iter(p.stdout.splitlines()); meta = np.fromstring(next(lines), sep=' ')
            if meta[0] != model.best_index_+1 or not np.isclose(meta[1], model.best_score_, rtol=3e-7, atol=3e-10):
                differences.append('best model')
            r = model.cv_results_
            expected = [np.column_stack([r[f'split{k}_test_score'] for k in range(3)]),
                        np.column_stack([r[f'split{k}_train_score'] for k in range(3)]),
                        r['mean_test_score'], r['rank_test_score'], model.predict(x)]
            actual = []
            for number, e in enumerate(expected):
                values = np.fromstring(next(lines), sep=' '); flat = e.ravel(order='F')
                actual.append(values.reshape(e.shape, order='F'))
                if values.shape != flat.shape or not np.allclose(values, flat, rtol=3e-7, atol=3e-10):
                    differences.append(f'CV/refit output {number}')
            count = int(next(lines)); assert count == 19
            folds = list(KFold(3).split(x))
            for fit in range(count):
                samples, k = map(int, next(lines).split())
                mean = np.fromstring(next(lines), sep=' ')
                components = np.fromstring(next(lines), sep=' ').reshape((k, 6), order='F')
                variance = np.fromstring(next(lines), sep=' ')
                coef = np.fromstring(next(lines), sep=' '); intercept = float(next(lines))
                tr, te = folds[fit % 3] if fit < 18 else (np.arange(len(x)), np.arange(len(x)))
                assert samples == len(tr)
                candidate = fit//3 if fit < 18 else int(meta[0])-1
                assert k == r['params'][candidate]['reduce__n_components']
                centered = x[tr]-x[tr].mean(axis=0); covariance = centered.T @ centered/(len(tr)-1)
                spectrum = np.linalg.eigvalsh(covariance)[::-1]
                bound = 64*np.finfo(float).eps*6*max(1., np.linalg.norm(covariance, 2))
                residual = np.linalg.norm(covariance@components.T-components.T*variance, ord=2)
                valid = (np.allclose(mean, x[tr].mean(axis=0), rtol=3e-13, atol=3e-13) and
                         np.allclose(components@components.T, np.eye(k), rtol=0, atol=3e-12) and
                         np.max(np.abs(variance-spectrum[:k])) < bound and residual < bound)
                projected_train = (x[tr]-mean)@components.T
                projected_test = (x[te]-mean)@components.T
                independent = Ridge(alpha=.3, solver='svd').fit(projected_train, y[tr])
                valid = valid and np.allclose(coef, independent.coef_, rtol=3e-7, atol=3e-10)
                valid = valid and np.isclose(intercept, independent.intercept_, rtol=3e-7, atol=3e-10)
                test_score = -np.mean((y[te]-independent.predict(projected_test))**2)
                train_score = -np.mean((y[tr]-independent.predict(projected_train))**2)
                if fit < 18:
                    valid = valid and np.isclose(test_score, actual[0][fit//3, fit % 3], rtol=3e-7, atol=3e-10)
                    valid = valid and np.isclose(train_score, actual[1][fit//3, fit % 3], rtol=3e-7, atol=3e-10)
                else:
                    valid = valid and np.allclose(independent.predict(projected_test), actual[4], rtol=3e-7, atol=3e-10)
                replay.append(dict(fit=fit, passed=bool(valid), eigen_residual=float(residual),
                    backward_error_bound=float(bound), cut_gap=float(spectrum[k-1]-spectrum[k]) if k < 6 else None,
                    native_components=components.tolist(), native_mean=mean.tolist(), native_variance=variance.tolist(),
                    native_coef=coef.tolist(), native_intercept=intercept))
                if not valid:
                    errors.append(f'independent eigenpair/regression replay {fit}')
            if not np.allclose(actual[2], actual[0].mean(axis=1), rtol=3e-12, atol=3e-12):
                errors.append('native mean score aggregation')
            ranks = np.array([1+np.count_nonzero(actual[2] > s) for s in actual[2]])
            if not np.array_equal(actual[3], ranks) or int(meta[0]) != np.argmin(ranks)+1:
                errors.append('native rank/best selection')
            if not np.isclose(meta[1], actual[2][int(meta[0])-1], rtol=3e-12, atol=3e-12):
                errors.append('native best score')
            if list(lines):
                errors.append('unexpected output')
        if differences:
            source_failures.append(dict(case='well-separated' if separated else 'near-degenerate', differences=differences))
            # This is a retained strict diagnostic, not Source equality. Independent
            # eigenpair and Source-Ridge replays certify the native computational
            # state; they do not certify matching basis choice or CV results.
            if separated or not a.allow_spectral_diagnostics or not replay or errors:
                errors.append('strict Source differences')
        result = dict(case='well-separated' if separated else 'near-degenerate', errors=errors,
                      source_differences=differences, independent_replays=replay, stdout=p.stdout, stderr=p.stderr,
                      source_test_scores=expected[0].tolist(), source_train_scores=expected[1].tolist(),
                      source_best_index=int(model.best_index_+1), source_best_score=float(model.best_score_))
        results.append(result)
        if errors:
            failures.append(dict(case=result['case'], errors=errors))
    a.report.write_text(json.dumps(dict(passed=not failures, failures=failures, cases=results,
        source_failures=source_failures, candidates_per_case=6, folds=3,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    print('PCA ARPACK pipeline search:', len(results), 'cases;', failures, 'strict Source differences:', source_failures, flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
