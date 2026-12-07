"""Joint coordinate estimators through target wrappers and pipelines, sklearn 1.6.1."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, ElasticNetCV, LassoCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from compare_union_mixed import sparse

SOLVERS = ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']
MODES = [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]
SHAPES = [(1, 1, 0, 1, 1, 1), (2, 1, 1, 0, 0, 0), (2, 2, 0, 1, 1, 0), (2, 2, 1, 0, 1, 1)]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configurations():
    shapes = [(2, 2, 0, 1, 1, 1), (2, 3, 1, 0, 0, 0), (2, 1, 1, 1, 1, 0), (1, 1, 0, 0, 0, 1)]
    controls = [(1, 0, 1, 0, 0), (2, 0, 2, 1, 1), (200, 1, 2, 1, 0), (200, 0, 1, 0, 1)]
    for seed, (graph, trans), shape, layout, selection, kind, control in itertools.product(
            [17, 61], MODES, shapes, range(3), range(2), range(2), controls):
        rank, k, inp, query, weighted, intercept = shape
        limit, gram, refits, prefit, positive = control
        yield dict(seed=seed, graph=graph, trans=trans, rank=rank, k=k, input=inp, query=query,
                   weighted=weighted, intercept=intercept, layout=layout, selection=selection, kind=kind,
                   limit=limit, gram=gram, refits=refits, prefit=prefit, positive=positive, tol=1e-10)
    for (graph, trans), shape, inp, kind, selection in itertools.product(MODES, [(2, 1), (2, 2)], range(2), [2, 3], range(2)):
        rank, k = shape
        yield dict(seed=17, graph=graph, trans=trans, rank=rank, k=k, input=inp, query=1-inp,
                   weighted=1, intercept=1, layout=0, selection=selection, kind=kind,
                   limit=200, gram=0, refits=2, prefit=0, positive=0, tol=1e-10)


def fixture(c):
    rng = np.random.RandomState(c['seed']); n = 19 if c['seed'] == 17 else 31
    x = rng.normal(1, .5, (n, 4)); q = rng.normal(1, .5, (4, 4))
    x[::3, ::2] = 0; q[::2, ::2] = 0
    y = x@np.array([[2., -1., .5], [-1.3, 3., 1.2], [.7, -.3, 2.], [.1, .4, -1.]])[:, :c['k']]+rng.normal(0, .03, (n, c['k']))
    weights = rng.uniform(.1, 2, n); weights[::7] = 0
    return sparse(x, c['layout']), sparse(q, c['layout']), y, weights


def source(c):
    x, q, y, weights = fixture(c)
    x = x if c['input'] else x.toarray(); q = q if c['query'] else q.toarray()
    options = dict(fit_intercept=bool(c['intercept']), positive=bool(c['positive']))
    options.update(max_iter=c['limit'], tol=c['tol'], selection='random' if c['selection'] else 'cyclic', random_state=17)
    if c['kind'] < 2:
        options.update(alpha=.03, warm_start=True, precompute=bool(c['gram']))
        if c['kind'] == 0: options['l1_ratio'] = .4
    else:
        options.update(alphas=[.3, .03, .003], cv=3, precompute=bool(c['gram']))
        if c['kind'] == 2: options['l1_ratio'] = .4
    leaf = [ElasticNet, Lasso, ElasticNetCV, LassoCV][c['kind']](**options)
    if c['prefit']:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); leaf.fit(x, 2*y+1, sample_weight=weights if c['weighted'] else None)
    model = leaf if c['graph'] == 1 else TransformedTargetRegressor(regressor=leaf, transformer=StandardScaler() if c['trans'] else None)
    if c['graph']: model = Pipeline([('regression', model)])
    kwargs = ({'regression__sample_weight': weights} if c['graph'] else {'sample_weight': weights}) if c['weighted'] else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for _ in range(c['refits']): model.fit(x, y[:, 0] if c['rank'] == 1 else y, **kwargs)
        final = model[-1] if c['graph'] else model
        fitted = final if c['graph'] == 1 else final.regressor_
        coef = np.atleast_2d(fitted.coef_); bias = np.asarray(fitted.intercept_).reshape(-1)
        if not c['intercept']: bias = np.zeros(c['k'])
        raw = np.asarray(fitted.predict(q)).reshape(q.shape[0], -1)
        pred = np.asarray(model.predict(q)).reshape(q.shape[0], -1)
        sx, _, _, _ = fixture(c); sx = sx if c['query'] else sx.toarray()
        train = np.asarray(model.predict(sx)).reshape(sx.shape[0], -1)
        scores = [model.score(sx, y), model.score(sx, y, sample_weight=weights)]
        iterations = np.atleast_1d(fitted.n_iter_).tolist()
        meta = [4, c['k'], len(iterations)]
        selected = [float(getattr(fitted, 'alpha_', .03)), float(getattr(fitted, 'l1_ratio_', .4 if c['kind'] in (0, 2) else 1.))]
    return dict(metadata=meta, selected=selected, iterations=iterations,
                matrices=[dict(shape=list(a.shape), data=a.ravel().tolist()) for a in [coef, bias[:, None], raw, pred, train]],
                scores=scores, warnings=[type(w.message).__name__ for w in caught])


def encode(c):
    x, q, y, weights = fixture(c)
    fields = [x.shape[0], 4, 4, c['k'], x.nnz, q.nnz]+[c[k] for k in
        ['kind', 'trans', 'rank', 'weighted', 'input', 'query', 'graph', 'positive', 'intercept']]+[c['selection'], c['limit'], c['gram'], c['refits'], c['prefit'], c['tol']]
    lines = [' '.join(map(str, fields))]
    for v in [x, q]:
        lines += [' '.join(map(str, v.indptr+1)), ' '.join(map(str, v.indices+1)), ' '.join(format(a, '.17g') for a in v.data)]
    lines += [' '.join(format(a, '.17g') for a in y.T.ravel()), ' '.join(format(a, '.17g') for a in weights)]
    return '\n'.join(lines)+'\n'


def parse(lines, i):
    meta = list(map(int, lines[i].split())); assert len(meta) == 3
    iterations = list(map(int, lines[i+1].split())); selected = list(map(float, lines[i+2].split())); i += 3; values = []
    for _ in range(5):
        shape = list(map(int, lines[i].split())); data = list(map(float, lines[i+1].split())); i += 2
        assert len(shape) == 2 and len(data) == np.prod(shape)
        values.append(dict(shape=shape, data=data))
    scores = list(map(float, lines[i].split())); assert len(scores) == 2
    return dict(metadata=meta, selected=selected, iterations=iterations, matrices=values, scores=scores), i+1


def differences(a, b):
    diff = [k for k in ['metadata', 'selected', 'iterations'] if a[k] != b[k]]
    for i, (v, w) in enumerate(zip(a['matrices'], b['matrices'])):
        if v['shape'] != w['shape']: diff.append('shape:'+str(i))
        if len(v['data']) != len(w['data']) or not np.allclose(v['data'], w['data'], rtol=3e-8, atol=3e-8, equal_nan=True): diff.append('data:'+str(i))
    if not np.allclose(a['scores'], b['scores'], rtol=3e-8, atol=3e-8, equal_nan=True): diff.append('scores')
    return diff


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True); ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    from sklearn.linear_model import _coordinate_descent, _base
    paths = [Path(__file__), root/'validation/compare_union_mixed.py', root/'app/reference_joint_coordinate_composition_driver.f90',
             Path(sys.executable), a.executable, Path(_coordinate_descent.__file__), Path(_base.__file__), Path(sklearn.compose._target.__file__), *root.glob('src/*.f90')]
    frozen = {str(p.resolve()): sha(p) for p in paths}; records = []
    for c in configurations():
        try: records.append(dict(config=c, source=source(c)))
        except (ValueError, TypeError) as e: records.append(dict(config=c, source_error=str(e), source_error_type=type(e).__name__))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records, inputs_sha256=frozen), indent=2)+'\n')
    accepted = [r for r in records if 'source' in r]
    p = subprocess.run([str(a.executable.resolve())], input=''.join(encode(r['config']) for r in accepted), capture_output=True, text=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout); a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures = []; i = 0
    if p.returncode: failures.append(dict(returncode=p.returncode, stdout=p.stdout[-1000:], stderr=p.stderr[-3000:]))
    else:
        lines = p.stdout.splitlines()
        for number, r in enumerate(records):
            if 'source' not in r: continue
            r['native'], i = parse(lines, i); diff = differences(r['native'], r['source'])
            if diff: failures.append(dict(index=number, differences=diff))
        assert i == len(lines)
    errors = [(i, r) for i, r in enumerate(records) if 'source_error' in r]
    def reject(item):
        number, r = item; c = r['config']
        p = subprocess.run([str(a.executable.resolve())], input=encode(c), capture_output=True, text=True)
        expected = 'coordinate CV requires one response; use MultiTask models for multiple responses'
        r.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr, native_error=expected)
        r['native_error_observed'] = bool(p.returncode) and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
        return number if not r['native_error_observed'] else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        failures += [dict(index=i, rejection=True) for i in pool.map(reject, errors) if i is not None]
    assert frozen == {p: sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records), accepted=len(accepted), rejected=len(errors), records=records,
        failures=failures, inputs_sha256=frozen, rtol=3e-8, atol=3e-8,
        versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('Joint coordinate composition:', len(records), 'configurations;', len(failures), 'failures', failures[:10], flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__': main()
