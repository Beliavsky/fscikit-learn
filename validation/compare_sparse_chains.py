"""Differential CSR RegressorChain/ClassifierChain workflows for native bases."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.linear_model import (LinearRegression, Ridge, SGDRegressor, SGDClassifier,
                                 PassiveAggressiveRegressor, PassiveAggressiveClassifier, Perceptron)
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.multioutput import RegressorChain, ClassifierChain
from sklearn.metrics import r2_score, accuracy_score
from compare_sparse_multioutput import feature_input, check_feature_input

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    rng = np.random.default_rng(seed)
    for mode in [0, 1]:
        for base in range(5 if mode == 0 else 7):
            for kind in range(7):
                cv = [0, 3, -3, 0, 3, 0, 3][kind]
                order = [0, 1, 2, 2, 0, 1, 0][kind]
                weighted = kind in [3, 4]
                t = 1 if kind == 6 else 3
                n, p, m = 36, 3, 7
                x, query = rng.normal(size=(n, p)), rng.normal(size=(m, p))
                x[rng.random(x.shape)<.3] = 0
                query[rng.random(query.shape)<.3] = 0
                weights = rng.uniform(.1, 2, n); weights[::7] = 0
                score_weights = rng.uniform(.1, 2, m); score_weights[0] = 0
                if mode == 0:
                    coefficients = rng.normal(size=(p, t))
                    y = x@coefficients + rng.normal(size=(n, t))*.05 + np.arange(t)
                    truth = query@coefficients + np.arange(t)
                    models = [LinearRegression(), Ridge(alpha=.7, tol=1.e-12),
                        SGDRegressor(learning_rate='constant', eta0=.02, alpha=.001,
                                     max_iter=4, tol=None, shuffle=False, random_state=0),
                        PassiveAggressiveRegressor(max_iter=4, tol=None, shuffle=False, random_state=0),
                        MLPRegressor(hidden_layer_sizes=(4,), max_iter=3, shuffle=False, random_state=0)]
                    method = 0
                else:
                    if base <= 2:
                        x = rng.poisson(2, size=(n, p)).astype(float)
                        query = rng.poisson(2, size=(m, p)).astype(float)
                    y = np.column_stack([rng.permutation(np.arange(n)%2) for _ in range(t)])
                    truth = rng.integers(0, 2, (m, t))
                    models = [MultinomialNB(alpha=.4), BernoulliNB(alpha=.4), ComplementNB(alpha=.4, norm=True),
                        SGDClassifier(loss='log_loss', learning_rate='constant', eta0=.02, alpha=.001,
                                      max_iter=4, tol=None, shuffle=False, random_state=0),
                        Perceptron(max_iter=4, tol=None, shuffle=False, random_state=0),
                        PassiveAggressiveClassifier(max_iter=4, tol=None, shuffle=False, random_state=0),
                        MLPClassifier(hidden_layer_sizes=(4,), max_iter=3, shuffle=False, random_state=0)]
                    method = (1 if base in [0, 1, 2, 3, 6] else 3) if kind in [2, 3, 4] else 0
                    if kind == 5 and base in [0, 1, 2, 3, 6]:
                        method = 2
                for layout in [0, 1]:
                    yield x, y, query, truth, weights, score_weights, copy.deepcopy(models[base]), dict(
                        seed=seed, mode=mode, base=base, kind=kind, cv=cv, order=order,
                        weighted=weighted, method=method, refit=kind in [1, 4], sparse_layout=layout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--results-dir', required=True, type=Path)
    parser.add_argument('--seed', action='append', type=int)
    args = parser.parse_args()
    executable = args.executable.resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    frozen = {str(p.resolve()):sha(p) for p in [executable, Path(__file__)]}
    checks, rejections = [], []
    cases = 0
    for seed in args.seed or [0, 7, 42, 2026, 314159]:
        for x, y, query, truth, w, sw, estimator, cfg in fixtures(seed):
            n, p = x.shape; m, t = truth.shape
            data, output = args.results_dir/'chain_input.txt', args.results_dir/'chain_actual.txt'
            with data.open('w') as stream:
                stream.write(' '.join(map(str, [cfg['mode'], cfg['base'], n, p, m, t, cfg['order'], cfg['cv'],
                    int(cfg['weighted']), cfg['method'], int(cfg['refit']), cfg['sparse_layout'], seed]))+'\n')
                for values in [w[None], sw[None], x, query, y, truth]:
                    np.savetxt(stream, values, fmt='%.17g')
            sx, sq = feature_input(x, cfg), feature_input(query, cfg)
            canonical_x, canonical_q = sx.copy(), sq.copy()
            for matrix in [canonical_x, canonical_q]:
                matrix.sum_duplicates(); matrix.sort_indices()
            reference_error = None
            with warnings.catch_warnings(), sklearn.config_context(enable_metadata_routing=bool(cfg['mode'] and cfg['weighted'])):
                warnings.simplefilter('ignore')
                if cfg['mode'] and cfg['weighted'] and 'sample_weight' in inspect.signature(estimator.fit).parameters:
                    estimator.set_fit_request(sample_weight=True)
                estimator.fit(canonical_x, y[:, 0]); before = estimator.predict(canonical_q)
                order = [None, list(range(t-1, -1, -1)), 'random'][cfg['order']]
                cv = cfg['cv'] or None
                if cv == -3:
                    ids = np.arange(n)
                    cv = [(ids[ids%3 != fold], ids[ids%3 == fold]) for fold in range(3)]
                method = ['predict', 'predict_proba', 'predict_log_proba', 'decision_function'][cfg['method']]
                model = (ClassifierChain(estimator, order=order, cv=cv, random_state=seed, chain_method=method)
                         if cfg['mode'] else RegressorChain(estimator, order=order, cv=cv, random_state=seed))
                states = []
                try:
                    kwargs = dict(sample_weight=w) if cfg['weighted'] else {}
                    model.fit(sx, y, **kwargs)
                    # Eager responses also catch source errors from feeding an
                    # unavailable/nonfinite response into a later head.
                    model.predict(sq)
                    if cfg['mode'] and cfg['base'] in [0, 1, 2, 3, 6]:model.predict_proba(sq)
                    if cfg['mode'] and cfg['base'] in [3, 4, 5]:model.decision_function(sq)
                    states.append(copy.deepcopy(model))
                    if cfg['refit']:
                        model.set_params(order=None, cv=None)
                        model.fit(sx, y[:, :1], **kwargs);states.append(copy.deepcopy(model))
                except (ValueError, TypeError) as error:
                    reference_error = error
            run = subprocess.run([str(executable), str(data), str(output)], cwd=ROOT, text=True, capture_output=True)
            diagnostic = run.stdout+run.stderr
            if reference_error is not None:
                assert run.returncode != 0 and 'fscikit-learn:' in diagnostic, (cfg, repr(reference_error), diagnostic)
                assert 'SIGFPE' not in diagnostic and 'Fortran runtime error' not in diagnostic, (cfg, diagnostic)
                rejections.append(dict(cfg, source_error=type(reference_error).__name__, message=str(reference_error)))
            else:
                assert run.returncode == 0, (cfg, diagnostic)
                lines = iter(output.read_text().splitlines())
                def vector(dtype=float):return np.fromstring(next(lines), sep=' ', dtype=dtype)
                def matrix(rows):return np.array([vector() for _ in range(rows)])
                def record(name, stage=0):checks.append(dict(cfg, name=name, stage=stage, passed=True))
                for stage, expected in enumerate(states):
                    features, count = vector(int)
                    assert features == p and count == len(expected.estimators_)
                    np.testing.assert_array_equal(vector(int)-1, expected.order_)
                    record('metadata_order', stage)
                    actual = matrix(m); wanted = expected.predict(sq)
                    if cfg['mode']:
                        np.testing.assert_array_equal(actual, wanted, err_msg=str((cfg, stage)))
                        scores = [accuracy_score(truth[:, :count], wanted), accuracy_score(truth[:, :count], wanted, sample_weight=sw)]
                    else:
                        np.testing.assert_allclose(actual, wanted, rtol=3.e-7, atol=3.e-8, err_msg=str((cfg, stage)))
                        scores = [r2_score(truth[:, :count], wanted), r2_score(truth[:, :count], wanted, sample_weight=sw)]
                    record('prediction', stage)
                    np.testing.assert_allclose(vector(), scores, rtol=3.e-7, atol=3.e-8, err_msg=str((cfg, stage)))
                    record('score', stage)
                    if cfg['mode']:
                        for j, head in enumerate(expected.estimators_):
                            assert int(vector(int)[0]) == len(head.classes_)
                            np.testing.assert_array_equal(vector(int), head.classes_)
                            record('head_classes_'+str(j), stage)
                        if cfg['base'] in [0, 1, 2, 3, 6]:
                            np.testing.assert_allclose(matrix(m), expected.predict_proba(sq), rtol=3.e-7, atol=3.e-8,
                                                       err_msg=str((cfg, stage, 'probability')))
                            record('probability', stage)
                        if cfg['base'] in [3, 4, 5]:
                            np.testing.assert_allclose(matrix(m), expected.decision_function(sq), rtol=3.e-7, atol=3.e-8,
                                                       err_msg=str((cfg, stage, 'decision')))
                            record('decision', stage)
                    else:
                        for j, head in enumerate(expected.estimators_):
                            flag = int(vector(int)[0])
                            if flag:
                                np.testing.assert_allclose(vector(), np.r_[head.coef_, head.intercept_, getattr(head, 't_', 0)],
                                    rtol=3.e-7, atol=3.e-8, err_msg=str((cfg, stage, j)))
                                record('coef_intercept_time_'+str(j), stage)
                native_before, native_after = vector(), vector()
                np.testing.assert_array_equal(native_before, native_after)
                np.testing.assert_allclose(native_before, before, rtol=3.e-7, atol=3.e-8, err_msg=str(cfg))
                assert not list(lines)
                record('prototype_preserved')
            check_feature_input(sx, cfg);check_feature_input(sq, cfg)
            cases += 1
        print('seed', seed, 'CSR chains passed', flush=True)
    assert all(sha(path) == digest for path, digest in frozen.items())
    report = dict(verification_complete=True, sklearn=sklearn.__version__, fixtures=cases, checks=checks,
                  source_rejections=rejections, executable_sha256=sha(executable), inputs_sha256=frozen)
    (args.results_dir/'sparse_chains.json').write_text(json.dumps(report, indent=2)+'\n')
    print(cases, 'CSR chain fixtures;', len(checks), 'groups;', len(rejections), 'source rejections')


if __name__ == '__main__':
    main()
