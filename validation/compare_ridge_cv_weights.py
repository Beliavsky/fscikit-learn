"""Dense public RidgeCV weights/defaults against sklearn 1.6.1."""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import subprocess
import tempfile
from contextlib import nullcontext
import warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    cases = []
    for seed in [7, 42, 815]:
        rng = np.random.RandomState(seed)
        for n, p in [(15, 3), (6, 11), (12, 1), (8, 4), (4, 3), (1, 2)]:
            x = rng.randn(n, p)
            y = x @ rng.randn(p) + .5 + rng.randn(n)*.25
            for fi in [False, True]:
                for cv in [0, 2, 3]:
                    if cv > n:
                        continue
                    for mode in [0, 1, 2, 4]:
                        w = .25+rng.rand(n)*2
                        if mode == 2:
                            w[:] = 2
                        cases.append((x, y, w, cv, fi, mode, np.array([.1, 1., 10.])))
                    if n > 3:
                        w = np.ones(n);w[1] = 0;w[-1] = 0
                        cases.append((x, y, w, cv, fi, 1, np.array([.1, 1., 10.])))
    # Partial fold failure: preserve NaN candidate scores and full-data refit.
    x = np.arange(12., dtype=float).reshape(4, 3)/5
    y = np.array([1., 2., -.5, 4.])
    for fi in [False, True]:
        cases.append((x, y, np.array([1., 0., 0., 0.]), 2, fi, 1, np.array([.1, 1., 10.])))
    # Explicit-fold zero alpha is allowed; LOO requires positive alpha.
    for fi in [False, True]:
        cases.append((x, y, np.ones(4), 2, fi, 0, np.array([0., 1., 10.])))
        cases.append((x, np.full(4, 2.), np.ones(4), 0, fi, 1, np.array([1., 1., .1])))

    def frame(case):
        x, y, w, cv, fi, mode, alphas = case
        n, p = x.shape
        values = [f'{n} {p} {cv} {int(fi)} {mode} {len(alphas)}\n']
        for array in [x.ravel(), y, w, alphas]:
            if len(array):
                values.append(' '.join(f'{v:.17g}' for v in array)+'\n')
        return ''.join(values)

    def source(case):
        x, y, w, cv, fi, mode, alphas = case
        weight = None if mode == 0 else float(w[0]) if mode == 2 else w[:-1] if mode == 3 else w
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='ignore'):
            warnings.simplefilter('always')
            model = RidgeCV(alphas=alphas.copy(), cv=cv or None, fit_intercept=fi,
                            scoring=None if cv == 0 else 'neg_mean_squared_error',
                            store_cv_results=cv == 0).fit(x, y, sample_weight=weight)
            if cv == 0:
                scores = -model.cv_results_.mean(axis=0)
            else:
                from sklearn.linear_model import Ridge
                scores = []
                for alpha in alphas:
                    fold_scores = []
                    for train, test in KFold(cv).split(x):
                        sw = None if weight is None else weight if np.isscalar(weight) else weight[train]
                        try:
                            fitted = Ridge(alpha=alpha, fit_intercept=fi).fit(x[train], y[train], sample_weight=sw)
                            score = -mean_squared_error(y[test], fitted.predict(x[test]))
                        except (ValueError, ZeroDivisionError):
                            score = np.nan
                        fold_scores.append(score)
                    scores.append(np.mean(fold_scores))
                scores = np.array(scores)
        return model, scores, [str(w.message) for w in caught]

    expected = [source(case) for case in cases]
    failures, checks = [], 0
    with nullcontext(args.report.parent/(args.report.stem+'_data')) as directory:
        folder = Path(directory)
        folder.mkdir(exist_ok=True)
        records = []
        for case, (model, scores, caught) in zip(cases, expected):
            x, y, w, cv, fi, mode, alphas = case
            records.append(dict(x=x.tolist(), y=y.tolist(), w=w.tolist(), cv=cv,
                fit_intercept=fi, weight_mode=mode, alphas=alphas.tolist(),
                alpha=float(model.alpha_), best_score=float(model.best_score_),
                scores=scores.tolist(), coefficients=model.coef_.tolist(),
                intercept=float(model.intercept_), predictions=model.predict(x).tolist(), warnings=caught))
        (folder/'source_cases.json').write_text(json.dumps(records, indent=2)+'\n')
        input_file, output = folder/'input.txt', folder/'output.txt'
        input_file.write_text(''.join(map(frame, cases)))
        with input_file.open() as stdin, output.open('w') as stdout:
            subprocess.run([str(args.executable.resolve())], stdin=stdin, stdout=stdout, check=True)
        tokens = iter(output.read_text().split())
        for index, (case, (model, scores, caught)) in enumerate(zip(cases, expected)):
            x, y, w, cv, fi, mode, alphas = case
            def numbers(n):
                return np.array([float(next(tokens)) for _ in range(n)])
            def compare(name, got, want, exact=False):
                nonlocal checks
                checks += 1
                equal = np.array_equal(got, want, equal_nan=True) if exact else np.allclose(
                    got, want, atol=3.e-8, rtol=3.e-8, equal_nan=True)
                if not equal:
                    failures.append(dict(case=index, field=name, n=len(y), p=x.shape[1], cv=cv,
                        fit_intercept=fi, weight_mode=mode, actual=np.asarray(got).tolist(),
                        expected=np.asarray(want).tolist()))
            header = numbers(3)
            compare('alpha', header[:1], [model.alpha_], True)
            compare('best_score', header[1:2], [model.best_score_])
            compare('intercept', header[2:], [model.intercept_])
            compare('metadata', numbers(2), [x.shape[1], 1], True)
            compare('candidate_scores', numbers(len(alphas)), scores)
            compare('coefficients', numbers(x.shape[1]), model.coef_)
            compare('predictions', numbers(len(y)), model.predict(x))
            compare('matrix_predictions', numbers(len(y)), model.predict(x))
        assert next(tokens, None) is None
        input_sha = hashlib.sha256(input_file.read_bytes()).hexdigest()
        output_sha = hashlib.sha256(output.read_bytes()).hexdigest()
    invalid = []
    for cv, mode, alphas in [(0, 1, [0.]), (0, 1, []), (0, 1, [-1.]),
                              (2, 1, [np.nan]), (1, 1, [1.]), (5, 1, [1.]),
                              (0, 3, [1.]), (2, 3, [1.])]:
        invalid.append((x, y, np.ones(len(y)), cv, True, mode, np.array(alphas)))
    # Use the fixed 4-row fixture for bounded split-count and weight checks.
    fixed_x = np.arange(12.).reshape(4, 3)/5
    fixed_y = np.array([1., 2., -.5, 4.])
    invalid = [(fixed_x, fixed_y, np.ones(4), cv, fi, mode, alphas)
               for _, _, _, cv, fi, mode, alphas in invalid]
    invalid += [(fixed_x, fixed_y, np.array([-1., 1., 1., 1.]), cv, True, 1, np.array([1.])) for cv in [0, 2]]
    rejected = []
    for index, case in enumerate(invalid):
        try:
            source(case)
        except (ValueError, ZeroDivisionError, AttributeError) as error:
            rejected.append(dict(case=index, source_type=type(error).__name__, source_message=str(error)))
        else:
            raise AssertionError(('source accepted invalid fixture', index))
        result = subprocess.run([str(args.executable.resolve())], input=frame(case), text=True, capture_output=True)
        assert result.returncode != 0 and 'fscikit-learn:' in result.stdout, (index, result)
    src = Path(inspect.getsourcefile(RidgeCV))
    report = dict(sklearn=sklearn.__version__, cases=len(cases), groups=checks,
                  matching_rejections=len(invalid), failures=failures,
                  rejection_details=rejected,
                  input_sha256=input_sha, output_sha256=output_sha,
                  data_directory=str(folder.resolve()),
                  source_cases_sha256=hashlib.sha256((folder/'source_cases.json').read_bytes()).hexdigest(),
                  reference_source=str(src), reference_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(len(cases), 'RidgeCV cases,', checks, 'groups,', len(failures), 'differences,', len(invalid), 'matching rejections')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
