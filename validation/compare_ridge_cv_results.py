"""Stored RidgeCV errors and persistent-estimator lifecycle, sklearn 1.6.1."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.linear_model import RidgeCV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    folder = args.report.parent/(args.report.stem+'_data')
    folder.mkdir(exist_ok=True)
    cases = [(np.arange(12.).reshape(6,2)/5, np.linspace(0.,1.,6), np.ones(6),
              0, True, 0, False, np.array([.1,1.,10.]))]
    for seed in [7, 42]:
        rng = np.random.RandomState(seed)
        for n, p in [(12, 3), (5, 9), (6, 1), (4, 3), (1, 2)]:
            x = rng.randn(n, p);y = x@rng.randn(p)+rng.randn(n)*.2+.75
            for fi in [False, True]:
                for mode in [0, 1, 2, 4]:
                    w = .25+rng.rand(n)*2
                    if mode == 2:
                        w[:] = 2
                    if mode == 4:
                        w[:] = 1
                        if n > 2:
                            w[1::2] = 0
                    cases.append((x, y, w, 0, fi, mode, True, np.array([.1, 1., 10.])))
                # Turning storage off retains the earlier array, even if the
                # current sample/candidate counts and CV strategy change.
                cases.append((x[:max(1, n-1)], y[:max(1, n-1)], np.ones(max(1, n-1)),
                              0, fi, 0, False, np.array([.5, 2.])))
                if n >= 4:
                    cases.append((x, y, np.ones(n), 2, fi, 1, False, np.array([.5, 2.])))
                cases.append((x, y, np.ones(n), 0, fi, 2, True, np.array([1.])))

    def frame(case):
        x, y, w, cv, fi, mode, store, alphas = case
        n, p = x.shape
        parts = [f'{n} {p} {cv} {int(fi)} {mode} {int(store)} {len(alphas)}\n']
        for values in [x.ravel(), y, w, alphas]:
            parts.append(' '.join(f'{v:.17g}' for v in values)+'\n')
        return ''.join(parts)

    model = RidgeCV()
    expected = []
    for case in cases:
        x, y, w, cv, fi, mode, store, alphas = case
        model.set_params(cv=cv or None, fit_intercept=fi, alphas=alphas.copy(),
                         store_cv_results=store, scoring=None if cv == 0 else 'neg_mean_squared_error')
        sw = None if mode == 0 else float(w[0]) if mode == 2 else w
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='ignore'):
            warnings.simplefilter('always')
            model.fit(x, y, sample_weight=sw)
        results = model.cv_results_.copy() if hasattr(model, 'cv_results_') else None
        # Candidate means are compared only when current results were stored;
        # the complete selection grid is independently covered by the weights
        # validator, including its retained numerical tie cases.
        expected.append(dict(results=None if results is None else results.tolist(),
            shape=[0, 0] if results is None else list(results.shape),
            scores=(-results.mean(axis=0)).tolist() if store else None,
            warnings=[str(w.message) for w in caught]))
    input_file, output = folder/'input.txt', folder/'output.txt'
    input_file.write_text(''.join(map(frame, cases)))
    (folder/'source.json').write_text(json.dumps(expected, indent=2)+'\n')
    with input_file.open() as stdin, output.open('w') as stdout:
        subprocess.run([str(args.executable.resolve())], stdin=stdin, stdout=stdout, check=True)
    tokens = iter(output.read_text().split());failures=[];groups=0
    for index, (case, wanted) in enumerate(zip(cases, expected)):
        shape = [int(next(tokens)), int(next(tokens))]
        got = np.array([float(next(tokens)) for _ in range(shape[0]*shape[1])]).reshape(shape, order='F')
        scores = np.array([float(next(tokens)) for _ in case[-1]])
        assert shape == wanted['shape'], (index, shape, wanted['shape'])
        groups += 2
        if wanted['results'] is not None and not np.allclose(got, wanted['results'], atol=3.e-8, rtol=3.e-8, equal_nan=True):
            failures.append(dict(case=index, field='cv_results', actual=got.tolist(), expected=wanted['results']))
        if wanted['scores'] is not None:
            groups += 1
            if not np.allclose(scores, wanted['scores'], atol=3.e-8, rtol=3.e-8, equal_nan=True):
                failures.append(dict(case=index, field='candidate_scores', actual=scores.tolist(), expected=wanted['scores']))
    assert next(tokens, None) is None
    invalid = cases[0][:3]+(2, True, 1, True, np.array([1.]))
    x, y, w, cv, fi, mode, store, alphas = invalid
    try:
        RidgeCV(cv=2, store_cv_results=True).fit(x, y, sample_weight=w)
    except ValueError:
        pass
    else:
        raise AssertionError('source accepted store_cv_results with explicit CV')
    p = subprocess.run([str(args.executable.resolve())], input=frame(invalid), text=True, capture_output=True)
    assert p.returncode != 0 and 'cv!=None and store_cv_results=True are incompatible' in p.stdout
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report = dict(cases=len(cases), groups=groups, matching_rejections=1, failures=failures,
                  artifacts={str(p.resolve()):sha(p) for p in [input_file, output, folder/'source.json']})
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(len(cases), 'stored-result/lifecycle cases,', groups, 'groups,', len(failures), 'differences')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
