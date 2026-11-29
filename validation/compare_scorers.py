"""Compare bound named scorer dispatch with sklearn 1.6.1 on native responses.

The frozen-response oracle isolates scorer semantics from estimator accuracy.
Native CV and grid-search integration is checked by test_scorers.f90.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import get_scorer, get_scorer_names


class RegressionResponse(RegressorMixin, BaseEstimator):
    def predict(self, x):
        return self.prediction


class ClassResponse(ClassifierMixin, BaseEstimator):
    def predict(self, x):
        return self.prediction

    def predict_proba(self, x):
        return self.response


class MarginResponse(ClassifierMixin, BaseEstimator):
    def predict(self, x):
        return self.prediction

    def decision_function(self, x):
        return self.response[:, 0] if len(self.classes_) == 2 else self.response


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    exe = args.exe.resolve()
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = {str(p.resolve()): digest(p) for p in [exe, Path(__file__)]}
    def run(name, task, x, y, p, weight):
        lines = [name, f'{task} {len(y)} {int(weight is not None)}']
        for a in [x, y, p, np.ones(len(y)) if weight is None else weight]:
            lines.append(' '.join(format(float(v), '.20e') for v in a))
        return subprocess.run([str(exe)], input='\n'.join(lines)+'\n',
                              capture_output=True, text=True, timeout=60)
    names = subprocess.run([str(exe)], input='names\n', capture_output=True,
                           text=True, check=True).stdout.split()
    assert len(names) == 56 and names == sorted(set(names))
    assert set(names) <= set(get_scorer_names())
    regression = {'d2_absolute_error_score','explained_variance','r2','neg_max_error',
        'neg_mean_absolute_error','neg_mean_absolute_percentage_error','neg_mean_gamma_deviance',
        'neg_mean_poisson_deviance','neg_mean_squared_error','neg_mean_squared_log_error',
        'neg_median_absolute_error','neg_root_mean_squared_error','neg_root_mean_squared_log_error'}
    response = {'roc_auc','average_precision','neg_log_loss','neg_brier_score'}
    accepted = rejected = warning_cases = cases = 0
    max_error = 0.
    counts = {name: 0 for name in names}
    rng = np.random.default_rng(20261129)
    for task in [0, 1, 2]:
        for n in [12, 31, 129]:
            for variant in range(3):
                x = np.arange(n, dtype=float) / n + rng.normal(0, .01, n)
                if task == 0:
                    y = rng.uniform(.1, 4., n)
                    p = rng.uniform(.1, 4., n)
                    if variant == 1:
                        y[:] = 2.
                    elif variant == 2:
                        y = np.round(y)
                        p = np.round(p)
                else:
                    classes = [[0, 1], [1, 3], [-4, 2, 9]][variant]
                    p = np.resize(classes, n).astype(float)
                    y = rng.choice(classes, n).astype(float)
                baseline = run('neg_mean_squared_error' if task == 0 else 'accuracy',
                               task, x, y, p, None)
                assert baseline.returncode == 0, baseline.stderr
                rows = baseline.stdout.splitlines()
                model = [RegressionResponse, ClassResponse, MarginResponse][task]()
                model.prediction = np.fromstring(rows[1], sep=' ')
                if task:
                    model.prediction = model.prediction.astype(int)
                    model.classes_ = np.fromstring(rows[2], sep=' ', dtype=int)
                    model.response = np.array([np.fromstring(row, sep=' ') for row in rows[3:]])
                for weighted in [False, True]:
                    weight = rng.uniform(.01, 3., n) if weighted else None
                    if weighted:
                        weight[:2] = 0
                    for name in names:
                        # Probability scorers require classifiers. Predict scorers
                        # also exercise integer predictions with regression losses.
                        if task == 0 and name not in regression:
                            continue
                        if task == 2 and (name in {'neg_log_loss','neg_brier_score'} or name.startswith('roc_auc_')):
                            continue
                        cases += 1
                        if cases % 200 == 0:
                            print('Named scorer cases:', cases, flush=True)
                        kwargs = {} if weight is None else {'sample_weight': weight}
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always')
                            try:
                                expected = get_scorer(name)(model, x[:, None], y, **kwargs)
                                error = None
                            except (ValueError, TypeError) as exc:
                                error = type(exc).__name__
                        warning_cases += bool(caught)
                        actual = run(name, task, x, y, p, weight)
                        if error:
                            assert actual.returncode != 0 and 'fscikit-learn:' in actual.stdout, (
                                name, task, variant, error, actual.stdout, actual.stderr)
                            rejected += 1
                            continue
                        assert actual.returncode == 0, (name, task, variant, actual.stderr)
                        value = float(actual.stdout.splitlines()[0])
                        assert np.isclose(value, expected, rtol=3e-12, atol=3e-13, equal_nan=True), (
                            name, task, n, variant, weighted, expected, value)
                        assert actual.stdout.splitlines()[1:] == rows[1:], 'scoring mutated responses'
                        if np.isfinite(value) and np.isfinite(expected):
                            max_error = max(max_error, abs(value-expected))
                        counts[name] += 1
                        accepted += 1
    assert all(count for name,count in counts.items() if not name.endswith('_samples')), counts
    # Explicit factory/native guards beyond Source response comparisons.
    guards = 0
    for name in ['not_a_scorer', 'precision_unknown', 'not_bound']:
        result = run(name, 0, np.arange(3.), np.ones(3), np.ones(3), None)
        assert result.returncode != 0 and 'fscikit-learn:' in result.stdout
        guards += 1
    assert all(digest(p) == sha for p, sha in inputs.items())
    report = dict(verification_complete=True, sklearn=sklearn.__version__, numpy=np.__version__,
        names=names, cases=cases, accepted=accepted, source_rejections=rejected,
        warning_cases=warning_cases, native_guards=guards, accepted_by_name=counts,
        max_absolute_error=max_error, inputs_sha256=inputs,
        oracle='sklearn get_scorer on frozen native estimator responses; not estimator parity')
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['cases','accepted','source_rejections',
        'warning_cases','native_guards','max_absolute_error']}))


if __name__ == '__main__':
    main()
