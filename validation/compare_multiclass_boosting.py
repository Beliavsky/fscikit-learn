"""Boosting OVR/OVO/ECOC integration against unmodified sklearn 1.6.1."""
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
from sklearn import config_context
from sklearn.base import is_classifier
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.multiclass import (OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier,
                               _ConstantPredictor, _predict_binary)

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for seed, mode, family, kind, variant in itertools.product(range(3), range(3), range(4), range(4), range(3)):
        if mode == 2 and family in [1, 3] or mode != 0 and kind == 3 or mode == 1 and kind == 2:
            continue
        seed = [0, 7, 42][seed]
        rng = np.random.RandomState(seed+123)
        n, p, m = 48, 4, 13
        x = rng.normal(size=(n, p))
        x[:, 2] = np.arange(n) % 3
        latent = x[:, 0]+.4*x[:, 1]
        y = np.array([-7, 4, 19])[np.searchsorted(np.quantile(latent, [1/3, 2/3]), latent)]
        if kind == 0:
            y = np.where(latent > 0, 19, -7)
        elif kind == 2:
            y[:] = -7
        if kind == 3:
            y = np.column_stack([np.zeros(n, int), np.ones(n, int), y == 4, x[:, 0] > 0]).astype(int)
        else:
            y = y[:, None]
        rows = rng.choice(n, size=m, replace=False)
        q = x[rows].copy()
        q[:, [0, 1, 3]] += .1*rng.normal(size=(m, 3))
        truth = y[rows]
        w = .4+rng.uniform(size=n)
        w[0] = 0
        sw = .5+np.arange(m)/m
        if family < 2 and variant > 0:
            x[::9, 0] = np.nan
            x[3::13, 1] = np.inf
            x[7::17, 3] = -np.inf
            q[::5, 0] = np.nan
            q[::7, 2] = 9  # unknown category is encoded as missing
        elif family >= 2 and variant == 2 and kind == 2:
            x[0, 0] = np.nan
            q[0, 0] = np.nan  # all heads are constants; no child fit/predict
        yield dict(seed=seed, mode=mode, family=family, kind=kind, variant=variant), x, y, q, truth, w, sw


def base_model(c):
    common = dict(max_depth=2, min_samples_leaf=3, learning_rate=.2, random_state=c['seed']+11)
    if c['family'] < 2:
        common.update(max_iter=4, max_bins=16, early_stopping=False)
        if c['variant'] > 0:
            common['categorical_features'] = [2]
        if c['variant'] == 2:
            common.update(monotonic_cst=[1, 0, 0, -1], interaction_cst='pairwise')
            common.update(class_weight='balanced' if c['family'] == 0 else None)
            if c['family'] == 1:
                del common['class_weight']
                common['loss'] = 'absolute_error'
        return [HistGradientBoostingClassifier, HistGradientBoostingRegressor][c['family']](**common)
    common['n_estimators'] = 4
    if c['variant'] == 2:
        common['subsample'] = .8
        if c['family'] == 3:
            common['loss'] = 'absolute_error'
    return [GradientBoostingClassifier, GradientBoostingRegressor][c['family']-2](**common)


def matrix(values):
    values = np.asarray(values)
    return values[:, None] if values.ndim == 1 else values


def parse(text):
    lines = iter(text.splitlines())
    values, heads = {}, []
    for line in lines:
        name, n, p = line.split()
        field = np.array([list(map(float, next(lines).split())) for _ in range(int(n))])
        assert field.shape == (int(n), int(p))
        if name == 'head_state':
            heads.append(field[0])
        else:
            assert name not in values
            values[name] = field
    values['head_state'] = np.array(heads)
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    exe = args.executable.resolve()
    digest = sha(exe)
    checks, configs, attribute_presence, errors = [], [], [], {}
    with config_context(enable_metadata_routing=True):
        for index, (c, x, y, q, truth, w, sw) in enumerate(fixtures()):
            model = base_model(c)
            if c['variant'] > 0:
                count_param = 'max_iter' if c['family'] < 2 else 'n_estimators'
                model.set_params(**{count_param:8, 'warm_start':True})
                clean = np.nan_to_num(x, nan=0, posinf=0, neginf=0)
                prefit_y = np.where(np.arange(len(x)) % 2 == 0, -5, 8) if is_classifier(model) else np.sin(np.arange(1, len(x)+1))
                model.fit(clean, prefit_y, sample_weight=w)
                model.set_params(**{count_param:4})
            if c['variant'] == 1:
                model.set_fit_request(sample_weight=True)
            parent = [OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier][c['mode']](model)
            if c['mode'] == 2:
                parent.set_params(random_state=c['seed'])
            labels = y if c['kind'] == 3 else y[:, 0]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                parent.fit(x, labels, **({'sample_weight':w} if c['variant'] == 1 else {}))
            wanted = dict(classes=matrix(parent.classes_),
                          # Native wrappers always store feature width, even when
                          # sklearn's constant first head exposes no such attribute.
                          metadata=np.array([[len(parent.classes_), len(parent.estimators_), x.shape[1]]]),
                          score=np.array([[parent.score(q, truth if c['kind'] == 3 else truth[:, 0], sample_weight=sw)]]))
            wanted['indicator' if c['kind'] == 3 else 'prediction'] = matrix(parent.predict(q))
            want_proba = want_decision = 0
            for name, key in [('predict_proba', 'probability'), ('decision_function', 'decision')]:
                try:
                    response = getattr(parent, name)(q)
                except AttributeError:
                    continue
                wanted[key] = matrix(response)
                if key == 'probability':want_proba = 1
                else:want_decision = 1
            if c['mode'] == 2:
                wanted['code_book'] = parent.code_book_
            state, raw, predictions = [], [], []
            for head in parent.estimators_:
                if isinstance(head, _ConstantPredictor):
                    state.append([1, head.y_[0], 0])
                else:
                    state.append([0, 0, head.n_iter_ if c['family'] < 2 else head.n_estimators_])
                raw.append(_predict_binary(head, q))
                predictions.append(head.predict(q))
            wanted.update(head_state=np.array(state), head_raw=np.array(raw).T, head_predict=np.array(predictions).T,
                          caller_state=np.array([[0, 0, 8 if c['variant'] > 0 else 0]]))
            if c['variant'] > 0:
                clean_q = np.nan_to_num(q, nan=0, posinf=0, neginf=0)
                wanted['caller_raw'] = matrix(_predict_binary(model, clean_q))
                wanted['caller_predict'] = matrix(model.predict(clean_q))
            header = [c[k] for k in ['seed', 'mode', 'family', 'kind', 'variant']]
            header += [len(x), x.shape[1], len(q), y.shape[1], want_proba, want_decision]
            payload = [' '.join(map(str, header))]
            payload += [' '.join(map(str, [*row, *target, weight])) for row, target, weight in zip(x, y, w)]
            payload += [' '.join(map(str, [*row, *target, weight])) for row, target, weight in zip(q, truth, sw)]
            run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', text=True, capture_output=True)
            assert run.returncode == 0, (c, run.stdout[-1000:], run.stderr[-3000:])
            actual = parse(run.stdout)
            assert actual.keys() == wanted.keys(), (c, actual.keys(), wanted.keys())
            for field, want in wanted.items():
                got = actual[field]
                if field in ['classes', 'metadata', 'prediction', 'indicator', 'head_state', 'caller_state', 'code_book']:
                    np.testing.assert_array_equal(got, want, err_msg=str((c, field)))
                else:
                    np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-10, err_msg=str((c, field)))
                    errors[field] = max(errors.get(field, 0.), float(np.max(np.abs(got-want), initial=0)))
                checks.append(dict(fixture=index, field=field, passed=True,
                                   oracle='source_counts/input_shape' if field == 'metadata' else 'unmodified_sklearn'))
            configs.append(c)
            attribute_presence.append(hasattr(parent, 'n_features_in_'))
            if (index+1) % 50 == 0:
                print(index+1, 'boosting multiclass fixtures passed', flush=True)
    assert sha(exe) == digest
    source = Path(sklearn.__file__).parent
    report = dict(verification_complete=True, profile=args.profile, fixtures=len(configs), comparison_groups=len(checks),
                  checks=checks, configurations=configs, source_parent_feature_attribute=attribute_presence,
                  max_absolute_errors=errors, sklearn=sklearn.__version__, numpy=np.__version__,
                  executable_sha256=digest, validator_sha256=sha(__file__),
                  source_sha256={p:sha(source/p) for p in ['multiclass.py', 'base.py',
                      'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py']},
                  inputs_sha256={p:sha(ROOT/p) for p in ['src/sklearn_multiclass.f90', 'src/sklearn_sgd_clone.f90',
                      'app/reference_multiclass_boosting_driver.f90', 'test/test_multiclass_boosting.f90']})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(len(configs), 'fixtures /', len(checks), 'boosting multiclass groups passed')


if __name__ == '__main__':
    main()
