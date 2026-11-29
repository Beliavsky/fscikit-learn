"""Voting/stacking boosting bases, OOF design and child-owned validation."""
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
from sklearn.base import clone
from sklearn.ensemble import (VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.model_selection import cross_val_predict
from compare_calibrated_boosting import parse

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed, kind, family, variant in itertools.product([0, 7, 42], range(4), range(2), range(6)):
        classifier = kind % 2 == 0
        ks = [1, 2, 3] if classifier and family == 0 else [2, 3] if classifier else [0]
        methods = [0, 1] if kind == 0 else [0, 1, 2] if kind == 2 else [0]
        for k, method in itertools.product(ks, methods):
            rng = np.random.RandomState(seed+917)
            n, m, d = 48, 11, 4
            x = rng.normal(size=(n, d));q = rng.normal(size=(m, d))
            x[:, 2] = np.arange(n) % 3;q[:, 2] = np.arange(m) % 3
            y = (np.arange(n) % k+1)*7-12 if classifier else 2*x[:, 0]-x[:, 1]+.1*rng.normal(size=n)
            w = .3+rng.uniform(size=n);w[0] = 0
            if family == 0 and variant >= 2:
                x[::9, 0] = np.nan;x[2::13, 1] = np.inf;x[4::17, 3] = -np.inf
                q[::4, 0] = np.nan;q[1::4, 1] = -np.inf;q[::5, 2] = 9
            c = dict(seed=seed, kind=kind, family=family, variant=variant, method=method, k=k)
            yield c, x, y, w, q

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args();exe = args.executable.resolve();digest = sha(exe)
    checks = [];configs = [];errors = {}
    for index, (c, x, y, w, q) in enumerate(fixtures()):
        seed, kind, family, variant, method, k = c.values()
        classifier = kind % 2 == 0;weighted = variant % 2 == 1;prefit = variant >= 4 and kind >= 2
        options = dict(max_depth=2, min_samples_leaf=3, random_state=seed, warm_start=True)
        if family == 0:
            cls = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
            options.update(max_iter=6, max_bins=16, early_stopping=False)
            if variant >= 2:options['categorical_features'] = [2]
        else:
            cls = GradientBoostingClassifier if classifier else GradientBoostingRegressor
            options['n_estimators'] = 6
        base = cls(**options)
        encoded = np.searchsorted(np.unique(y), y) if classifier else y
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            base.fit(x, encoded, sample_weight=w)
        base.set_params(**{'max_iter' if family == 0 else 'n_estimators':3})
        import copy
        second = copy.deepcopy(base);second.set_params(max_depth=1)
        estimators = [('a', base), ('b', second), ('unused', 'drop')]
        final_cls = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
        final = final_cls(max_iter=3, max_depth=2, min_samples_leaf=3, max_bins=16,
                          early_stopping=False, random_state=seed+13)
        if kind == 0:parent = VotingClassifier(estimators, voting='hard' if method == 1 else 'soft', weights=[1,2,999])
        elif kind == 1:parent = VotingRegressor(estimators, weights=[1,2,999])
        else:
            cls = StackingClassifier if classifier else StackingRegressor
            kwargs = dict(final_estimator=final, cv='prefit' if prefit else 3, passthrough=variant >= 2)
            if classifier:kwargs['stack_method'] = ['auto', 'decision_function', 'predict'][method]
            parent = cls(estimators, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            parent.fit(x, y, sample_weight=w if weighted else None)
        wanted = dict(transform=parent.transform(q), prediction=parent.predict(q)[:, None])
        if classifier:
            wanted['classes'] = parent.classes_[None]
            if kind != 0 or method != 1:wanted['probability'] = parent.predict_proba(q)
        for b in range(2):
            wanted[f'caller{b+1}'] = np.array([[6]])
            wanted[f'child{b+1}'] = np.array([[6 if prefit else 3]])
        if kind >= 2:
            columns = []
            for b, child in enumerate([base, second]):
                response = parent.stack_method_[b] if classifier else 'predict'
                if prefit:raw = getattr(child, response)(x)
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        raw = cross_val_predict(clone(child), x, encoded, cv=3 if classifier else parent.cv,
                            method=response, params={'sample_weight':w} if weighted else None)
                if raw.ndim == 1:raw = raw[:, None]
                if classifier and response == 'predict_proba' and k == 2:raw = raw[:, 1:]
                columns.append(raw)
            if variant >= 2:columns.append(x)
            wanted['training'] = np.column_stack(columns)
            if not prefit:
                for j in range(6):wanted[f'fold{j+1}'] = np.array([[3]])
        payload = [' '.join(map(str, [*c.values(), len(x), len(q), x.shape[1]]))]
        payload += [' '.join(map(str, [*row, target, weight])) for row, target, weight in zip(x,y,w)]
        payload += [' '.join(map(str, row)) for row in q]
        run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', capture_output=True, text=True)
        assert run.returncode == 0, (c, run.stdout[-200:], run.stderr[-3000:])
        actual = parse(run.stdout)
        assert actual.keys() == wanted.keys(), (c, actual.keys(), wanted.keys())
        for key, expected in wanted.items():
            got = actual[key]
            if key == 'classes' or key.startswith(('child','caller','fold')) or key == 'prediction' and classifier:
                np.testing.assert_array_equal(got, expected, err_msg=str((c,key)))
            else:
                np.testing.assert_array_equal(np.isnan(got), np.isnan(expected), err_msg=str((c,key)))
                np.testing.assert_array_equal(np.isposinf(got), np.isposinf(expected), err_msg=str((c,key)))
                np.testing.assert_array_equal(np.isneginf(got), np.isneginf(expected), err_msg=str((c,key)))
                np.testing.assert_allclose(got, expected, atol=3e-11, rtol=3e-11, err_msg=str((c,key)))
                finite = np.isfinite(expected)
                errors[key] = max(errors.get(key,0.), float(np.max(abs(got[finite]-expected[finite]),initial=0)))
            checks.append(dict(fixture=index, field=key, passed=True))
        configs.append(c)
        if (index+1) % 50 == 0:print(index+1, 'boosting voting/stacking fixtures passed', flush=True)
    assert sha(exe) == digest
    args.report.write_text(json.dumps(dict(verification_complete=True, profile=args.profile, fixtures=len(configs),
        comparison_groups=len(checks), checks=checks, configurations=configs, max_absolute_errors=errors,
        sklearn=sklearn.__version__, executable_sha256=digest, validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs), 'fixtures /', len(checks), 'boosting voting/stacking groups passed')

if __name__ == '__main__':main()
