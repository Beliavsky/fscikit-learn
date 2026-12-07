"""CSR TransformedTargetRegressor and mixed Pipeline comparisons to sklearn 1.6.1."""
from pathlib import Path
import argparse, ast, concurrent.futures, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, QuantileTransformer
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, Lasso, SGDRegressor, HuberRegressor, PoissonRegressor
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.dummy import DummyRegressor
from sklearn.neural_network import MLPRegressor
from compare_union_mixed import sparse


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configurations():
    for seed, base, trans, (rank, k), layout, inp, query, weighted, graph in itertools.product(
            [17, 61], range(7), range(8), [(1, 1), (2, 1), (2, 2)], range(3), range(2), range(2), range(2), range(2)):
        yield dict(seed=seed, base=base, trans=trans, rank=rank, k=k, layout=layout,
                   input=inp, query=query, weighted=weighted, graph=graph, prefit=0)
    for seed, base in itertools.product([17, 61], range(7, 12)):
        shapes = [(1, 1), (2, 1), (2, 2)] if base in (10, 11) else [(1, 1), (2, 1)]
        transforms = [0, 6] if base == 9 else [0, 1]
        for trans, (rank, k), layout, query, weighted, graph, prefit in itertools.product(
                transforms, shapes, range(3), range(2), range(2), range(4), range(2)):
            yield dict(seed=seed, base=base, trans=trans, rank=rank, k=k, layout=layout,
                       input=1, query=query, weighted=weighted, graph=graph, prefit=prefit)


def fixture(c):
    rng = np.random.RandomState(c['seed']); n = 13 if c['seed'] == 17 else 23
    x = rng.uniform(.1, 2, (n, 4)); q = rng.uniform(.1, 2, (3, 4))
    x[::3, ::2] = 0; q[::2, ::2] = 0
    y = np.exp(.7+.15*x[:, :c['k']]+rng.normal(0, .03, (n, c['k'])))
    weights = rng.uniform(.1, 2, n); weights[::7] = 0
    return sparse(x, c['layout']), sparse(q, c['layout']), y, weights


def source(c):
    x, q, y, weights = fixture(c)
    if not c['input']: x = x.toarray()
    if not c['query']: q = q.toarray()
    bases = {0: lambda: None, 1: lambda: Ridge(alpha=.2, solver='lsqr', tol=1e-10),
             2: lambda: ElasticNet(alpha=.03, l1_ratio=.4, max_iter=2000, tol=1e-10, warm_start=True),
             3: lambda: Lasso(alpha=.03, max_iter=2000, tol=1e-10, warm_start=True),
             4: lambda: KNeighborsRegressor(n_neighbors=3, weights='distance', algorithm='brute'),
             5: lambda: KernelRidge(alpha=.3, kernel='linear'), 6: DummyRegressor,
             7: lambda: SGDRegressor(max_iter=5, tol=None, shuffle=False, learning_rate='constant', eta0=.01, random_state=17, warm_start=True),
             8: lambda: HuberRegressor(alpha=.1, tol=1e-7, max_iter=200, warm_start=True),
             9: lambda: PoissonRegressor(alpha=.1, tol=1e-9, max_iter=300, warm_start=True),
             10: lambda: MLPRegressor(hidden_layer_sizes=(3,), solver='lbfgs', random_state=17, max_iter=50, max_fun=200, tol=1e-9, warm_start=True),
             11: lambda: RadiusNeighborsRegressor(radius=100, weights='distance', algorithm='brute')}
    base = bases[c['base']]()
    transforms = {0: lambda: None, 1: StandardScaler,
                  2: lambda: MinMaxScaler(feature_range=(-2, 3)), 3: MaxAbsScaler, 4: RobustScaler,
                  5: lambda: QuantileTransformer(n_quantiles=5, subsample=None),
                  6: lambda: FunctionTransformer(np.log, np.exp, validate=True),
                  7: lambda: FunctionTransformer(lambda a: np.hstack([a, 2*a+1]), lambda a: a[:, :a.shape[1]//2], validate=True)}
    if c['prefit'] and base is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); base.fit(x, 2*y[:, 0]+1)
    model = TransformedTargetRegressor(regressor=base, transformer=transforms[c['trans']]())
    workflow = model
    if c['graph']:
        def encode(a):
            if c['graph'] == 2: return 2*(a.toarray() if sp.issparse(a) else a)
            return 2*a if sp.issparse(a) else sp.csr_matrix(2*a)
        prefix = FunctionTransformer(encode, check_inverse=False)
        if c['graph'] == 3: prefix = Pipeline([('encode', prefix), ('pass', 'passthrough')])
        workflow = Pipeline([('features', prefix), ('target', model)])
    fit_y = y[:, 0] if c['rank'] == 1 else y
    kwargs = ({'target__sample_weight': weights} if c['graph'] else {'sample_weight': weights}) if c['weighted'] else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); workflow.fit(x, fit_y, **kwargs)
        fitted = workflow[-1] if c['graph'] else workflow
        prefix_q = workflow[:-1].transform(q) if c['graph'] else q
        raw = np.asarray(fitted.regressor_.predict(prefix_q)).reshape(q.shape[0], -1)
        pred = np.asarray(workflow.predict(q)).reshape(q.shape[0], -1)
        sx, _, _, _ = fixture(c); sx = sx if c['query'] else sx.toarray()
        train = np.asarray(workflow.predict(sx)).reshape(sx.shape[0], -1)
        scores = [workflow.score(sx, y), workflow.score(sx, y, sample_weight=weights)]
        selected = y[::max(1, len(y)//10)]
        consistent = np.allclose(selected, fitted.transformer_.inverse_transform(fitted.transformer_.transform(selected)), rtol=1e-5, atol=1e-8)
    return dict(metadata=[c['rank'], c['k'], raw.shape[1], 4, 1, int(consistent)],
                matrices=[dict(shape=list(v.shape), data=v.ravel().tolist()) for v in [raw, pred, train]],
                scores=scores, warnings=[type(w.message).__name__ for w in caught])


def encode(c):
    x, q, y, weights = fixture(c)
    fields = [x.shape[0], 4, 3, c['k'], x.nnz, q.nnz] + [c[k] for k in
        ['base', 'trans', 'rank', 'weighted', 'input', 'query', 'layout', 'graph', 'prefit']]
    lines = [' '.join(map(str, fields))]
    for v in [x, q]:
        lines += [' '.join(map(str, v.indptr+1)), ' '.join(map(str, v.indices+1)), ' '.join(format(a, '.17g') for a in v.data)]
    lines += [' '.join(format(a, '.17g') for a in y.T.ravel()), ' '.join(format(a, '.17g') for a in weights)]
    return '\n'.join(lines)+'\n'


def parse(lines, i):
    meta = list(map(int, lines[i].split())); assert len(meta) == 6; i += 1; matrices = []
    for _ in range(3):
        shape = list(map(int, lines[i].split())); data = list(map(float, lines[i+1].split())); i += 2
        assert len(shape) == 2 and len(data) == np.prod(shape)
        matrices.append(dict(shape=shape, data=data))
    scores = list(map(float, lines[i].split())); assert len(scores) == 2
    return dict(metadata=meta, matrices=matrices, scores=scores), i+1


def differences(a, b, c):
    result = []
    if a['metadata'] != b['metadata']: result.append('metadata')
    # Existing leaf solver contracts are kept separate from wrapper arithmetic.
    rtol, atol = ((2e-6, 2e-8) if c['base'] == 10 else ((3e-8, 3e-8) if c['base'] in (8, 9) else (3e-10, 1e-12)))
    for i, (v, w) in enumerate(zip(a['matrices'], b['matrices'])):
        if v['shape'] != w['shape']: result.append('shape:'+str(i))
        if len(v['data']) != len(w['data']) or not np.allclose(v['data'], w['data'], rtol=rtol, atol=atol, equal_nan=True):
            result.append('data:'+str(i))
    if not np.allclose(a['scores'], b['scores'], rtol=rtol, atol=atol, equal_nan=True): result.append('scores')
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--oracles', type=Path); ap.add_argument('--oracle-source', type=Path); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root/'validation/compare_union_mixed.py', root/'app/reference_target_csr_driver.f90', a.executable,
             Path(sys.executable), Path(sklearn.compose._target.__file__), Path(sklearn.pipeline.__file__), *root.glob('src/*.f90')]
    origin = None
    if a.oracles:
        assert a.oracle_source
        paths += [a.oracles, a.oracle_source]
    frozen = {str(p.resolve()): sha(p) for p in paths}; records = []
    if a.oracles:
        cache = json.loads(a.oracles.read_text(encoding='utf8'))
        assert sha(a.oracle_source) == cache['inputs_sha256'][str(Path(__file__).resolve())]
        def signature(path):
            tree = ast.parse(Path(path).read_text(encoding='utf8'))
            functions = {n.name: ast.dump(n, include_attributes=False) for n in tree.body if isinstance(n, ast.FunctionDef)}
            return hashlib.sha256(''.join(functions[n] for n in ['source', 'fixture', 'configurations']).encode()).hexdigest()
        assert signature(__file__) == signature(a.oracle_source)
        source_inputs = [Path(sys.executable), root/'validation/compare_union_mixed.py',
                         Path(sklearn.compose._target.__file__), Path(sklearn.pipeline.__file__)]
        for path in source_inputs: assert sha(path) == cache['inputs_sha256'][str(path.resolve())]
        records = cache['records']
        assert [r['config'] for r in records] == list(configurations())
        assert all(set(r) in ({'config', 'source'}, {'config', 'source_error', 'source_error_type'}) for r in records)
        origin = dict(path=str(a.oracles.resolve()), sha256=sha(a.oracles), source_copy=str(a.oracle_source.resolve()),
                      source_copy_sha256=sha(a.oracle_source), source_function_sha256=signature(__file__),
                      verified_source_inputs={str(p.resolve()): sha(p) for p in source_inputs},
                      method='Reused original Source expectations after checking original harness hash, unchanged Source/fixture/configuration ASTs, recorded interpreter/helper/Source-file hashes and every configuration')
    else:
        assert not a.oracle_source
        for c in configurations():
            try: records.append(dict(config=c, source=source(c)))
            except (ValueError, TypeError) as e:
                records.append(dict(config=c, source_error=str(e), source_error_type=type(e).__name__))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records, inputs_sha256=frozen, oracle_origin=origin), indent=2)+'\n')
    accepted = [r for r in records if 'source' in r]; failures = []; attempts = []
    for start in range(0, len(accepted), 256):
        batch = accepted[start:start+256]
        while batch:
            p = subprocess.run([str(a.executable.resolve())], input=''.join(encode(r['config']) for r in batch), capture_output=True, text=True)
            lines = p.stdout.splitlines(); i = 0; complete = 0
            for r in batch:
                try: value, after = parse(lines, i)
                except (ValueError, IndexError, AssertionError): break
                r['native'] = value; i = after; complete += 1
                diff = differences(value, r['source'], r['config'])
                if diff: r['differences'] = diff
            if complete < len(batch):
                assert p.returncode, (start, complete, p.stdout[-1000:])
                failed = batch[complete]; failed.update(native_failure=dict(returncode=p.returncode, stdout='\n'.join(lines[i:]), stderr=p.stderr))
                attempts.append(failed['native_failure']); batch = batch[complete+1:]
            else:
                assert not p.returncode and i == len(lines); break
    def reject(r):
        p = subprocess.run([str(a.executable.resolve())], input=encode(r['config']), capture_output=True, text=True)
        return dict(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    rejections = [r for r in records if 'source_error' in r]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for r, value in zip(rejections, pool.map(reject, rejections)): r.update(value)
    for i, r in enumerate(records):
        if 'source_error' in r:
            assert r['config']['weighted'] and r['config']['base'] in (4, 10, 11), r
            assert "unexpected keyword argument 'sample_weight'" in r['source_error'], r
            expected = {4: ['voting base has no native weighted fit', 'kneighbors_regressor CSR fit does not accept sample_weight',
                            'KNeighborsRegressor fit does not accept sample_weight'],
                        10: ['MLP fit has no sample_weight in sklearn 1.6.1', 'mlp_regressor CSR fit does not accept sample_weight',
                             'MLP fit does not accept sample_weight in sklearn 1.6.1'],
                        11: ['RadiusNeighborsRegressor fit does not accept sample_weight', 'radius_neighbors_regressor CSR fit does not accept sample_weight']}[r['config']['base']]
            r['native_error_expected'] = expected
            r['native_error_observed'] = bool(r['returncode']) and any(s in r['stdout'] for s in expected)
            if not r['native_error_observed'] or any(s in r['stderr'] for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error']):
                failures.append(dict(index=i, rejection=True))
        elif 'native_failure' in r: failures.append(dict(index=i, native_failure=True))
        elif 'differences' in r: failures.append(dict(index=i, differences=r['differences']))
    assert frozen == {p: sha(p) for p in frozen}, 'Comparison inputs changed'
    a.report.write_text(json.dumps(dict(configurations=len(records), accepted=len(accepted), rejected=len(records)-len(accepted),
        failures=failures, records=records, inputs_sha256=frozen, native_attempts=attempts,
        tolerances=dict(default=[3e-10, 1e-12], huber_glm=[3e-8, 3e-8], mlp=[2e-6, 2e-8]), oracle_origin=origin,
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)), indent=2)+'\n')
    print('CSR transformed targets:', len(records), 'configurations;', len(failures), 'failures', failures[:10], flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__': main()
