"""Successive-halving schedules, candidate order, CV tables and final refits.

Reference: installed sklearn 1.6.1 _search_successive_halving.py (BSD-3-Clause).
This validation adapter is an original MIT contribution.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import sklearn
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV, KFold
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import GaussianNB
import sklearn.model_selection._search_successive_halving as source


def fixtures():
    # Different resource policies exercise exhaust adjustment, fractional factors,
    # early resource limits, repeated aggressive rounds, finite random sampling,
    # explicit folds, weights and joint matrix targets.
    policies = [(0, 0, 0, 3., 0), (0, 0, 1, 2., 0),
                (12, 48, 0, 2., 0), (12, 24, 0, 2., 1),
                (10, 60, 0, 2.5, 0), (0, 0, 0, 4., 1)]
    for task, random, seed, policy in itertools.product(range(3), range(2), [0, 7], policies):
        minimum, maximum, mode, factor, aggressive = policy
        # Classification needs enough rows for all classes in its default rule.
        if task == 1 and minimum == 10:
            minimum = 24
        yield dict(task=task, random=random, seed=seed, minimum=minimum, maximum=maximum,
                   mode=mode, factor=factor, aggressive=aggressive, candidates=7 if random else 0,
                   resource=0, cv=3, refit=1, train=1, weighted=seed != 0)
    for random, seed, cv, refit in itertools.product(range(2), [0, 7], [2, -4], range(2)):
        yield dict(task=0, random=random, seed=seed, minimum=1, maximum=16,
                   mode=0, factor=2., aggressive=0, candidates=0,
                   resource=1, cv=cv, refit=refit, train=0, weighted=True)
    for task, seed, cv in itertools.product(range(3), [0, 7], [-3, 4]):
        yield dict(task=task, random=1, seed=seed, minimum=0, maximum=0,
                   mode=1, factor=3., aggressive=1, candidates=0,
                   resource=0, cv=cv, refit=0, train=0, weighted=False)
    for task, seed, aggressive in itertools.product([3, 4, 5], [0, 7], range(2)):
        yield dict(task=task, random=0, seed=seed, minimum=12, maximum=72,
                   mode=0, factor=2., aggressive=aggressive, candidates=0,
                   resource=0, cv=3, refit=1, train=1, weighted=False)
    base = dict(task=0, random=0, seed=0, minimum=12, maximum=72,
                mode=0, factor=2., aggressive=0, candidates=0,
                resource=0, cv=3, refit=1, train=0, weighted=False)
    for change in [dict(factor=1.), dict(factor=.5), dict(minimum=80),
                   dict(minimum=-1), dict(maximum=-1), dict(random=1, candidates=-1),
                   dict(random=1, candidates=0, minimum=0, mode=2),
                   dict(resource=1, maximum=0), dict(minimum=1)]:
        yield {**base, **change}


def run(executable, report, limit=None):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(Path(source.__file__)): sha(source.__file__), str(executable): sha(executable)}
    failures = []
    checks = []
    cases = list(fixtures())
    if limit is not None:
        cases = cases[:limit]
    with tempfile.TemporaryDirectory(prefix='fsklearn-halving-inputs-') as tmp:
        data = Path(tmp)/'input.txt'
        for number, c in enumerate(cases):
            rng = np.random.RandomState(c['seed'] + 123)
            n, p = 72, 4
            x = rng.normal(size=(n, p))
            y = x @ np.array([1.3, -.7, .4, .1]) + .2*rng.normal(size=n) + 1.1
            if c['task'] == 1:
                y = np.where(y > np.median(y), 9, -4)
            target = np.column_stack((y, 2*y+1)) if c['task'] == 2 else y
            weights = .3 + rng.uniform(size=n) if c['weighted'] else np.ones(n)
            alphas = np.array([.0001, .01, .1, .5, 1., 3., 10., 30., 100.])
            if c['task'] in [3, 5]:
                alphas = np.arange(4, dtype=float)
            if c['task'] == 4:
                alphas = np.arange(65, dtype=float)
            grid = dict(var_smoothing=alphas) if c['task'] == 1 else dict(alpha=alphas, fit_intercept=[True, False])
            if c['resource']:
                grid = dict(fit_intercept=[True, False])
            estimator = GaussianNB() if c['task'] == 1 else Ridge(solver='svd')
            cv = c['cv']
            if cv < 0:
                cv = [(a[1:], b) for a, b in KFold(-cv).split(x)]
            minimum = c['minimum'] or {0: 'smallest' if c['random'] else 'exhaust', 1: 'smallest', 2: 'exhaust'}[c['mode']]
            kwargs = dict(cv=cv, scoring='accuracy' if c['task'] == 1 else 'neg_mean_squared_error',
                          random_state=c['seed'], factor=c['factor'], min_resources=minimum,
                          max_resources=c['maximum'] or 'auto', aggressive_elimination=bool(c['aggressive']),
                          refit=bool(c['refit']), return_train_score=bool(c['train']), error_score='raise',
                          resource='alpha' if c['resource'] else 'n_samples')
            if c['task'] >= 3:
                def special(model, features, targets):
                    if c['task'] == 4:
                        return -len(features)
                    if c['task'] == 5:
                        return np.nan
                    return [np.nan, np.inf, -np.inf, 1.][round(model.alpha)]
                kwargs['scoring'] = special
            if c['random']:
                kwargs['n_candidates'] = c['candidates'] or 'exhaust'
            cls = HalvingRandomSearchCV if c['random'] else HalvingGridSearchCV
            header = [n, p, c['task'], c['random'], c['seed'], c['factor'], c['minimum'], c['maximum'],
                      c['mode'], c['aggressive'], c['candidates'], c['refit'], c['train'], c['resource'],
                      c['cv'], len(alphas), int(c['weighted'])]
            data.write_text(' '.join(map(str, header))+'\n'+' '.join(map(str, alphas))+'\n' +
                            '\n'.join(' '.join(map(str, row)) for row in np.column_stack((x, y, weights)))+'\n')
            native = subprocess.run([str(executable), str(data)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    model = cls(estimator, grid, **kwargs).fit(x, target, sample_weight=weights)
            except Exception as exc:
                checks.append(dict(case=number, paired_rejection=native.returncode != 0, source_error=str(exc)))
                if native.returncode == 0:
                    failures.append(dict(case=number, kind='source_rejection', config=c))
                continue
            errors = []
            if native.returncode:
                errors.append('native exit: '+native.stderr[-1500:])
            else:
                lines = iter(native.stdout.splitlines())
                meta = np.fromstring(next(lines), sep=' ')
                expected = [model.n_iterations_, model.n_required_iterations_, model.n_possible_iterations_,
                            model.min_resources_, model.max_resources_, model.n_remaining_candidates_, model.best_index_+1]
                if not np.array_equal(meta[:7], expected):
                    errors.append('metadata')
                if not np.isclose(meta[7], model.best_score_, rtol=2e-8, atol=2e-10, equal_nan=True):
                    errors.append('best score')
                if not np.array_equal(np.fromstring(next(lines), sep=' '), model.n_candidates_):
                    errors.append('candidate schedule')
                if not np.array_equal(np.fromstring(next(lines), sep=' '), model.n_resources_):
                    errors.append('resource schedule')
                count = int(next(lines))
                r = model.cv_results_
                if count != len(r['params']):
                    errors.append('result count')
                for i in range(count):
                    row = np.fromstring(next(lines), sep=' ')
                    params = r['params'][i]
                    exact = [r['iter'][i], r['n_resources'][i], params.get('alpha', params.get('var_smoothing')), int(params.get('fit_intercept', True))]
                    if not np.array_equal(row[:4], exact):
                        errors.append(f'candidate order/parameters {i}')
                    expected_scores = [r['mean_test_score'][i], r['std_test_score'][i], r['rank_test_score'][i]]
                    expected_scores += [r[f'split{j}_test_score'][i] for j in range(model.n_splits_)]
                    if not np.allclose(row[4:], expected_scores, rtol=2e-8, atol=2e-10, equal_nan=True):
                        errors.append(f'CV scores/rank {i}')
                    if c['train']:
                        train = np.fromstring(next(lines), sep=' ')
                        if not np.allclose(train, [r[f'split{j}_train_score'][i] for j in range(model.n_splits_)], rtol=2e-8, atol=2e-10, equal_nan=True):
                            errors.append(f'train scores {i}')
                if c['refit']:
                    prediction = np.fromstring(next(lines), sep=' ')
                    expected_prediction = np.asarray(model.predict(x)).ravel(order='F')
                    if not np.allclose(prediction, expected_prediction, rtol=2e-8, atol=2e-10):
                        errors.append('refit prediction')
                if list(lines):
                    errors.append('unexpected output')
            checks.append(dict(case=number, config=c, errors=errors))
            if errors:
                failures.append(checks[-1])
    assert frozen == {p: sha(p) for p in frozen}
    result = dict(configurations=len(cases), checks=checks, failures=failures,
                  sklearn=sklearn.__version__, inputs_sha256=frozen)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2)+'\n')
    print('Successive halving:', len(cases), 'cases;', len(failures), 'failures', flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    raise SystemExit(0 if run(args.executable.resolve(), args.report, args.limit) else 1)
