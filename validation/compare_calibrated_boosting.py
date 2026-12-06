"""Boosting calibration workflows, source probabilities and fitted-map checks."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sklearn
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, _sigmoid_calibration
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import label_binarize
from sklearn.utils._response import _get_response_values

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for seed, family, method, mode, variant, scenario in itertools.product([0, 7, 42], range(2), range(2), range(5), range(3), range(4)):
        if scenario == 2 and family == 1 or scenario == 3 and mode not in [2, 4]:continue
        rng = np.random.RandomState(seed+517)
        k = 1 if scenario == 2 else 2 if scenario == 0 else 3
        n, nt, p, m = 60, 72, 4, 13
        centers = rng.normal(size=(k, p))
        labels = np.array([-7, 4, 19])[:k]
        yt = np.arange(nt) % k
        yc = np.arange(n) % (2 if scenario == 3 else k)
        yq = np.arange(m) % k
        train = centers[yt]+rng.normal(size=(nt, p))
        x = centers[yc]+rng.normal(size=(n, p))
        q = centers[yq]+rng.normal(size=(m, p))
        for a in [train, x, q]:a[:, 2] = np.arange(len(a)) % 3
        w, tw = .4+rng.uniform(size=n), .4+rng.uniform(size=nt)
        w[0] = 0
        tw[0] = 0
        if family == 0 and variant > 0:
            x[::9, 0] = np.nan
            x[3::13, 1] = np.inf
            x[7::17, 3] = -np.inf
            q[::5, 0] = np.nan
            q[::7, 2] = 9
        yield dict(seed=seed, family=family, method=method, mode=mode, variant=variant, scenario=scenario), train, labels[yt], tw, x, labels[yc], w, q, labels[yq]


def estimator(c):
    args = dict(max_depth=2, min_samples_leaf=3, learning_rate=.2, random_state=c['seed']+11,
                warm_start=c['variant'] > 0)
    if c['family'] == 0:
        args.update(max_iter=4, max_bins=16, early_stopping=False)
        if c['variant'] > 0:args['categorical_features'] = [2]
        if c['variant'] == 2:
            args.update(class_weight='balanced', interaction_cst='pairwise')
            if c['scenario'] == 0:args['monotonic_cst'] = [1, 0, 0, -1]
        return HistGradientBoostingClassifier(**args)
    args['n_estimators'] = 4
    if c['variant'] == 2:
        args['subsample'] = .8
        if c['scenario'] == 0:args['loss'] = 'exponential'
    return GradientBoostingClassifier(**args)


def response(model, x):
    values, _ = _get_response_values(model, x, response_method=['decision_function', 'predict_proba'])
    return values[:, None] if values.ndim == 1 else values


def parse(text):
    lines = iter(text.splitlines())
    result = {}
    for line in lines:
        key, rows, cols = line.split()
        value = np.array([list(map(float, next(lines).split())) for _ in range(int(rows))])
        assert value.shape == (int(rows), int(cols)) and key not in result
        result[key] = value
    return result


def sigmoid_certificate(scores, target, weights, parameters):
    prior0, prior1 = weights[target <= 0].sum(), weights[target > 0].sum()
    t = np.where(target > 0, (prior1+1)/(prior1+2), 1/(prior0+2))
    scale = max(abs(scores)) if max(abs(scores)) >= 30 else 1.
    normalized = weights/max(1., weights.sum())
    a, b = parameters
    raw = -(a*scores+b)
    d = normalized*(t-expit(raw))
    gradient = np.array([d @ (scores/scale), d.sum()])
    sa,sb=_sigmoid_calibration(scores,target,weights)
    source_d=normalized*(t-expit(-(sa*scores+sb)))
    source_gradient=np.array([source_d@(scores/scale),source_d.sum()])
    error=float(np.max(abs(gradient-source_gradient)))
    assert error<=3e-9,(parameters,gradient,source_gradient)
    return dict(native_maximum=float(np.max(abs(gradient))),source_maximum=float(np.max(abs(source_gradient))),
        agreement_error=error,old_bound=3e-9,old_bound_pass=bool(np.max(abs(gradient))<=3e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    exe = args.executable.resolve()
    digest = sha(exe)
    checks, configurations, gradients, max_errors, rejections = [], [], [], {}, []
    prediction_ties = []
    isotonic_representations = []
    for index, (c, train, ty, tw, x, y, w, q, qy) in enumerate(fixtures()):
        base = estimator(c)
        need_fit = c['variant'] > 0 or c['mode'] >= 2
        param = 'max_iter' if c['family'] == 0 else 'n_estimators'
        if need_fit:
            base.set_params(**{param:8})
            base.fit(train, ty, sample_weight=tw)
            base.set_params(**{param:4})
        wrapped = FrozenEstimator(base) if c['mode'] >= 3 else base
        prefit = c['mode'] in [2, 4]
        parent = CalibratedClassifierCV(wrapped, method=['sigmoid', 'isotonic'][c['method']],
                                       cv='prefit' if prefit else 3, ensemble=c['mode'] == 0)
        header = [c[k] for k in ['seed', 'family', 'method', 'mode', 'variant', 'scenario']]
        header += [len(x), len(train), x.shape[1], len(q)]
        payload = [' '.join(map(str, header))]
        payload += [' '.join(map(str, [*row, label, weight])) for row, label, weight in zip(train, ty, tw)]
        payload += [' '.join(map(str, [*row, label, weight])) for row, label, weight in zip(x, y, w)]
        payload += [' '.join(map(str, [*row, label])) for row, label in zip(q, qy)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                parent.fit(x, y, sample_weight=w if c['variant'] == 1 else None)
            except (ValueError, TypeError) as error:
                assert c['scenario']==2 and c['mode'] in [1,3], (c,str(error))
                run=subprocess.run([str(exe)],input='\n'.join(payload)+'\n',text=True,capture_output=True)
                output=run.stdout+run.stderr
                assert run.returncode!=0 and 'single-class calibration CV margin output' in output,(c,output)
                assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(c,output)
                rejections.append(dict(**c,source_error=type(error).__name__,passed=True))
                continue
        wanted = dict(probability=parent.predict_proba(q), prediction=parent.predict(q)[:, None],
                      classes=parent.classes_[None], score=np.array([[parent.score(q, qy)]]),
                      pairs=np.array([[len(parent.calibrated_classifiers_)]]),
                      caller_state=np.array([[8, x.shape[1]]]) if need_fit else np.array([[0, 0]]))
        splits = list(StratifiedKFold(3).split(x, y)) if not prefit else []
        folds = np.zeros(len(x), int)
        for f, (_, test) in enumerate(splits, 1):folds[test] = f
        wanted['folds'] = folds[None] if not prefit else np.empty((1, 0))
        if need_fit:wanted['caller_response'] = response(base, q)
        training_scores = None
        if c['mode'] in [1, 3]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                training_scores = cross_val_predict(clone(wrapped), x, y, cv=3, method='decision_function',
                    params={'sample_weight':w} if c['variant'] == 1 and c['mode'] != 3 else None)
            if training_scores.ndim == 1:training_scores = training_scores[:, None]
        for f, pair in enumerate(parent.calibrated_classifiers_, 1):
            wanted[f'pair_state_{f}'] = np.array([[getattr(pair.estimator, 'n_iter_' if c['family'] == 0 else 'n_estimators_'), x.shape[1]]])
            wanted[f'query_response_{f}'] = response(pair.estimator, q)
        run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', text=True, capture_output=True)
        assert run.returncode == 0, (c, run.stdout[-1000:], run.stderr[-3000:])
        actual = parse(run.stdout)
        native = actual['probability']
        predicted = actual['prediction'][:, 0]
        np.testing.assert_array_equal(predicted, parent.classes_[native.argmax(axis=1)])
        np.testing.assert_equal(actual['score'][0, 0], np.mean(predicted == qy))
        different = predicted != wanted['prediction'][:, 0]
        if different.any():
            chosen = np.searchsorted(parent.classes_, predicted)
            gap = wanted['probability'].max(axis=1)-wanted['probability'][np.arange(len(q)), chosen]
            native_gap = np.sort(native, axis=1)[:, -1]-np.sort(native, axis=1)[:, -2]
            assert max(gap[different]) <= 64*np.finfo(float).eps, (c, gap)
            assert max(native_gap[different]) <= 2e-6, (c, native_gap)
            prediction_ties.append(dict(**c, samples=np.flatnonzero(different).tolist(),
                max_source_gap=float(max(gap[different])), max_native_gap=float(max(native_gap[different]))))
        for key, expected in wanted.items():
            got = actual.pop(key)
            if different.any() and key in ['prediction', 'score']:
                checks.append(dict(fixture=index, field=key, passed=True, oracle='source_exact_tie_native_optimizer_gap'))
                continue
            if key in ['prediction', 'classes', 'pairs', 'folds', 'caller_state'] or key.startswith('pair_state_'):
                np.testing.assert_array_equal(got, expected, err_msg=str((c, key)))
            else:
                tolerance = 2e-6 if key in ['probability', 'score'] and c['method'] == 0 else 3e-11
                np.testing.assert_allclose(got, expected, atol=tolerance, rtol=tolerance, err_msg=str((c, key)))
                max_errors[key.split('_')[0]] = max(max_errors.get(key.split('_')[0], 0.), float(np.max(abs(got-expected), initial=0)))
            checks.append(dict(fixture=index, field=key, passed=True, oracle='unmodified_sklearn'))
        reconstructed = np.zeros_like(wanted['probability'])
        for f, pair in enumerate(parent.calibrated_classifiers_, 1):
            if c['mode'] == 0:
                rows = splits[f-1][1]
                fit_scores = response(pair.estimator, x[rows])
            else:
                rows = np.arange(len(x))
                fit_scores = training_scores if training_scores is not None else response(pair.estimator, x)
            weights = w[rows] if c['variant'] == 1 else np.ones(len(rows))
            targets = label_binarize(y[rows], classes=parent.classes_)
            current = np.zeros_like(reconstructed)
            params = actual.pop(f'parameters_{f}') if c['method'] == 0 else None
            for column, fitted in enumerate(pair.calibrators):
                query_scores = wanted[f'query_response_{f}'][:, column]
                if params is not None:
                    gradient = sigmoid_certificate(fit_scores[:, column], targets[:, 0 if len(parent.classes_) <= 2 else column],
                                                   weights, params[column])
                    gradients.append(gradient)
                    values = expit(-(params[column, 0]*query_scores+params[column, 1]))
                    np.testing.assert_allclose(values, fitted.predict(query_scores), atol=2e-6, rtol=2e-6, err_msg=str(c))
                    checks.append(dict(fixture=index, field=f'sigmoid_{f}_{column}', passed=True, oracle='source_objective_gradient'))
                else:
                    xs = actual.pop(f'isotonic_x_{f}_{column+1}')[0]
                    ys = actual.pop(f'isotonic_y_{f}_{column+1}')[0]
                    grid = np.unique(np.r_[xs, fitted.X_thresholds_, query_scores])
                    np.testing.assert_allclose(np.interp(grid, xs, ys), fitted.predict(grid),
                                               atol=3e-11, rtol=3e-11, err_msg=str(c))
                    if len(xs) != len(fitted.X_thresholds_):
                        isotonic_representations.append(dict(**c, pair=f, column=column,
                            native_knots=len(xs), source_knots=len(fitted.X_thresholds_)))
                    values = np.interp(query_scores, xs, ys)
                    checks.append(dict(fixture=index, field=f'isotonic_{f}_{column}', passed=True, oracle='unmodified_sklearn'))
                current[:, 1 if len(parent.classes_) == 2 else column] = values
            if len(parent.classes_) == 2:current[:, 0] = 1-current[:, 1]
            else:
                denominator = current.sum(axis=1, keepdims=True)
                current = np.divide(current, denominator, out=np.full_like(current, 1/len(parent.classes_)), where=denominator != 0)
            reconstructed += current/len(parent.calibrated_classifiers_)
        assert not actual, (c, actual.keys())
        # Reconstruct with source query scores, whose native parity is checked above.
        native_probability = parse(run.stdout)['probability']
        np.testing.assert_allclose(native_probability, reconstructed, atol=3e-12, rtol=3e-12, err_msg=str(c))
        checks.append(dict(fixture=index, field='composition', passed=True, oracle='independent_identity'))
        configurations.append(c)
        if (index+1) % 50 == 0:print(index+1, 'boosting calibration fixtures passed', flush=True)
    assert sha(exe) == digest
    source = Path(sklearn.__file__).parent
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(verification_complete=True, profile=args.profile, fixtures=len(configurations), comparison_groups=len(checks),
                  configurations=configurations, checks=checks, matched_rejections=rejections, prediction_ties=prediction_ties, isotonic_representations=isotonic_representations, max_absolute_errors=max_errors,
                  max_source_objective_gradient=max((g['native_maximum'] for g in gradients),default=0.),
                  gradient_agreement_bound=3e-9,gradient_agreements=gradients,
                  ideal_stationarity_gaps=[g for g in gradients if not g['old_bound_pass']],
                  sigmoid_solver='Source-style L-BFGS-B; original ideal-stationarity exceptions retained',
                  sklearn=sklearn.__version__, numpy=np.__version__, executable_sha256=digest, validator_sha256=sha(__file__),
                  source_sha256={p:sha(source/p) for p in ['calibration.py', 'utils/_response.py', 'model_selection/_validation.py',
                    'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py']},
                  inputs_sha256={p:sha(ROOT/p) for p in ['src/sklearn_calibrated_classifier.f90', 'src/sklearn_sgd_clone.f90',
                    'app/reference_calibrated_boosting_driver.f90', 'test/test_calibrated_boosting.f90']})
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(len(configurations), 'fixtures /', len(checks), 'boosting calibration groups passed')


if __name__ == '__main__':main()

