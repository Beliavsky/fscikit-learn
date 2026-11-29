"""Independent/chain boosting outputs against unmodified sklearn 1.6.1."""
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
from sklearn.ensemble import (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier, RegressorChain, ClassifierChain

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS = ['predict', 'predict_proba', 'decision_function', 'predict_log_proba']


def fixtures():
    for seed_index, wrapper, family, variant, scenario in itertools.product(range(3), range(4), range(2), range(3), range(3)):
        seed = [0, 7, 42][seed_index]
        methods = ([0, 1, 2, 4] if family == 0 else [0, 1, 2, 3, 4]) if wrapper == 3 else [0]
        for method in methods:
            rng = np.random.RandomState(seed+321)
            n, p, m = 48, 4, 13
            t = 1 if scenario == 1 else 3
            x = rng.normal(size=(n, p))
            x[:, 2] = np.arange(n) % 3
            if wrapper < 2:
                y = np.column_stack([2*x[:, 0]-x[:, 1], x[:, 0]+2*x[:, 3], .8*x[:, 1]**2+.2*x[:, 0]])
                if scenario == 2:y[:, 0] = 1.25
            else:
                y = np.column_stack([x[:, 0] > 0, x[:, 1] > .1, x[:, 0]+x[:, 1] > 0]).astype(int)
                if wrapper == 2 and scenario == 0:
                    y[:, 0] = np.where(y[:, 0], 19, -7)
                    y[:, 1] = np.array([-3, 2, 8])[np.searchsorted(np.quantile(x[:, 1], [1/3, 2/3]), x[:, 1])]
                if family == 0 and scenario in [1, 2]:y[:, 0] = 0
            y = y[:, :t]
            rows = rng.choice(n, size=m, replace=False)
            q = x[rows].copy()
            q[:, [0, 1, 3]] += .1*rng.normal(size=(m, 3))
            truth = y[rows]
            w = .4+rng.uniform(size=n)
            w[0] = 0
            sw = .5+np.arange(m)/m
            if family == 0 and variant > 0:
                q[::7, 2] = 9
                if wrapper in [0, 2]:
                    x[::9, 0] = np.nan
                    x[3::13, 1] = np.inf
                    x[7::17, 3] = -np.inf
                    q[::5, 0] = np.nan
            chain = wrapper in [1, 3]
            yield dict(seed=seed, wrapper=wrapper, family=family, variant=variant, scenario=scenario,
                       method=method, cv=3 if chain and (variant == 1 or scenario == 1) else 0,
                       ordering=(seed_index+variant+scenario) % 3 if chain else 0), x, y, q, truth, w, sw


def base_model(c):
    reg = c['wrapper'] < 2
    common = dict(max_depth=2, min_samples_leaf=3, learning_rate=.2, random_state=c['seed']+11)
    if c['family'] == 0:
        common.update(max_iter=4, max_bins=16, early_stopping=False)
        if c['variant'] > 0:common['categorical_features'] = [2]
        if c['variant'] == 2:
            common['interaction_cst'] = 'pairwise'
            if reg:common['loss'] = 'absolute_error'
            else:common['class_weight'] = 'balanced'
            if c['wrapper'] == 0 or c['wrapper'] == 2 and c['scenario'] != 0:
                common['monotonic_cst'] = [1, 0, 0, -1]
        return (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(**common)
    common['n_estimators'] = 4
    if c['variant'] == 2:
        common['subsample'] = .8
        if reg:common['loss'] = 'absolute_error'
        elif c['wrapper'] == 3:common['loss'] = 'exponential'
    return (GradientBoostingRegressor if reg else GradientBoostingClassifier)(**common)


def matrix(value):
    value = np.asarray(value)
    return value[:, None] if value.ndim == 1 else value


def parse(text):
    lines = iter(text.splitlines())
    values = {}
    for line in lines:
        key, rows, cols = line.split()
        value = np.array([list(map(float, next(lines).split())) for _ in range(int(rows))])
        assert value.shape == (int(rows), int(cols)) and key not in values
        values[key] = value
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    sklearn.set_config(enable_metadata_routing=True)
    exe = args.executable.resolve()
    digest = sha(exe)
    checks, configs, errors = [], [], {}
    for index, (c, x, y, q, truth, w, sw) in enumerate(fixtures()):
        model = base_model(c)
        reg = c['wrapper'] < 2
        if c['variant'] > 0:
            count_param = 'max_iter' if c['family'] == 0 else 'n_estimators'
            model.set_params(**{count_param:8, 'warm_start':True})
            clean = np.nan_to_num(x, nan=0, posinf=0, neginf=0)
            prefit = np.sin(np.arange(1, len(x)+1)) if reg else np.where(np.arange(len(x)) % 2 == 0, -5, 8)
            model.fit(clean, prefit, sample_weight=w)
            model.set_params(**{count_param:4})
        if c['variant'] == 1:model.set_fit_request(sample_weight=True)
        if c['wrapper'] == 0:parent = MultiOutputRegressor(model)
        elif c['wrapper'] == 2:parent = MultiOutputClassifier(model)
        else:
            order = None if c['ordering'] == 0 else list(range(y.shape[1]-1, -1, -1)) if c['ordering'] == 1 else 'random'
            options = dict(order=order, cv=c['cv'] or None, random_state=c['seed'])
            if c['wrapper'] == 3:
                options['chain_method'] = ['predict_log_proba', 'decision_function', 'predict_proba'] if c['method'] == 4 else METHODS[c['method']]
            parent = (RegressorChain if reg else ClassifierChain)(model, **options)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            parent.fit(x, y, **({'sample_weight':w} if c['variant'] == 1 else {}))
        wanted = dict(prediction=matrix(parent.predict(q)),
                      score=np.array([[parent.score(q, truth, **({'sample_weight':sw} if reg else {}))]]),
                      metadata=np.array([[x.shape[1], y.shape[1]]]),
                      caller_state=np.array([[8, x.shape[1]]]) if c['variant'] > 0 else np.array([[0, 0]]))
        if c['wrapper'] in [1, 3]:wanted['order'] = np.asarray(parent.order_)[None]+1
        if c['wrapper'] == 2:
            for j, prob in enumerate(parent.predict_proba(q), 1):wanted[f'probability_{j}'] = prob
        elif c['wrapper'] == 3:
            wanted['probability'] = parent.predict_proba(q)
            wanted['decision'] = parent.decision_function(q)
            wanted['chain_method'] = np.array([[METHODS.index(parent.chain_method_)+1]])
        for j, head in enumerate(parent.estimators_, 1):
            width = x.shape[1]+j-1 if c['wrapper'] in [1, 3] else x.shape[1]
            probe = np.column_stack([q, *[np.full(len(q), .17*k) for k in range(1, j)]]) if width > x.shape[1] else q
            wanted[f'head_state_{j}'] = np.array([[head.n_iter_ if c['family'] == 0 else head.n_estimators_, head.n_features_in_]])
            wanted[f'head_predict_{j}'] = matrix(head.predict(probe))
            if not reg:
                wanted[f'head_probability_{j}'] = head.predict_proba(probe)
                wanted[f'head_decision_{j}'] = matrix(head.decision_function(probe))
                wanted[f'head_classes_{j}'] = head.classes_[None]
        header = [c[k] for k in ['seed', 'wrapper', 'family', 'variant', 'scenario']]
        header += [len(x), x.shape[1], len(q), y.shape[1], c['method'], c['cv'], c['ordering']]
        payload = [' '.join(map(str, header))]
        payload += [' '.join(map(str, [*row, *target, weight])) for row, target, weight in zip(x, y, w)]
        payload += [' '.join(map(str, [*row, *target, weight])) for row, target, weight in zip(q, truth, sw)]
        run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', text=True, capture_output=True)
        assert run.returncode == 0, (c, run.stdout[-1000:], run.stderr[-3000:])
        actual = parse(run.stdout)
        assert actual.keys() == wanted.keys(), (c, actual.keys(), wanted.keys())
        for key, want in wanted.items():
            got = actual[key]
            exact = key in ['metadata', 'order', 'chain_method', 'caller_state'] or key.startswith(('head_state_', 'head_classes_'))
            exact |= not reg and (key == 'prediction' or key.startswith('head_predict_'))
            if exact:np.testing.assert_array_equal(got, want, err_msg=str((c, key)))
            else:
                np.testing.assert_allclose(got, want, atol=3e-10, rtol=3e-10, err_msg=str((c, key)))
                errors[key.split('_')[0]] = max(errors.get(key.split('_')[0], 0.), float(np.max(np.abs(got-want), initial=0)))
            checks.append(dict(fixture=index, field=key, passed=True,
                               oracle='input_shape' if key == 'metadata' else
                               'source_fitted_state/native_default' if key == 'caller_state' else 'unmodified_sklearn'))
        configs.append(c)
        if (index+1) % 50 == 0:print(index+1, 'boosting multioutput/chain fixtures passed', flush=True)
    assert sha(exe) == digest
    source = Path(sklearn.__file__).parent
    report = dict(verification_complete=True, profile=args.profile, fixtures=len(configs), comparison_groups=len(checks),
                  checks=checks, configurations=configs, max_absolute_errors=errors, sklearn=sklearn.__version__,
                  numpy=np.__version__, executable_sha256=digest, validator_sha256=sha(__file__),
                  source_sha256={p:sha(source/p) for p in ['multioutput.py', 'utils/_response.py',
                      'model_selection/_validation.py', 'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py']},
                  inputs_sha256={p:sha(ROOT/p) for p in ['src/sklearn_multioutput.f90', 'src/sklearn_sgd_clone.f90',
                      'app/reference_multioutput_boosting_driver.f90', 'test/test_multioutput_boosting.f90']})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(len(configs), 'fixtures /', len(checks), 'boosting multioutput/chain groups passed')


if __name__ == '__main__':main()
