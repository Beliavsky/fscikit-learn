"""Compare Pipeline dense/CSR composition and estimator tails to sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, MaxAbsScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.kernel_ridge import KernelRidge
from sklearn.naive_bayes import MultinomialNB
from compare_union_mixed import sparse, matrices


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixture(c):
    rng = np.random.RandomState(61)
    x = rng.uniform(.1, 3, (12, 4)); q = rng.uniform(.1, 3, (3, 4))
    x[::3, ::2] = 0; q[::2, ::2] = 0
    yr = 1 + np.abs(2*x[:, 0]-x[:, 1]+.3*x[:, 2])
    yi = np.where(yr > np.median(yr), 3, 8)
    ym = np.column_stack([yr, .3*yr+x[:, 0]])
    im = np.column_stack([yi, np.where(x[:, 1] > np.median(x[:, 1]), 2, 7)])
    return sparse(x, c['layout']), sparse(q, c['layout']), yr, yi, ym, im, np.arange(1, 13, dtype=float)


def configurations():
    chains = [(a, b) for a, b in itertools.product(range(7), [0, 1, 2, 3, 4, 5, 6])]
    chains += [(7, 0), (7, 1), (7, 3), (8, 0), (8, 1), (8, 3)]
    for first, second in chains:
        for inp, query, layout, op in itertools.product(range(2), range(2), range(3), range(2)):
            yield dict(first=first, second=second, tail=0, task=0, input=inp, query=query,
                       layout=layout, weighted=0, operation=op,
                       inverse=int(first < 7 and second < 7 and first != 5 and second != 5))
    tails = [(1, 1), (1, 3), (2, 2), (3, 1), (3, 3), (4, 2), (4, 4),
             (5, 1), (5, 3), (6, 2), (6, 4), (7, 1), (7, 3), (8, 2)]
    for first, second in [(0, 0), (1, 2), (2, 1), (2, 3), (6, 0), (7, 3), (8, 3)]:
        for (tail, task), inp, query, layout, weighted in itertools.product(tails, range(2), range(2), range(3), range(2)):
            yield dict(first=first, second=second, tail=tail, task=task, input=inp, query=query,
                       layout=layout, weighted=weighted, operation=1, inverse=0)
            if task == 4:
                yield dict(first=first, second=second, tail=tail, task=task, input=inp, query=query,
                           layout=layout, weighted=weighted, operation=2, inverse=0)


def source(c):
    calls = [0, 0]
    def dd(x):
        calls[0] += 1
        return 2*(x.toarray() if sp.issparse(x) else x)
    def ss(x):
        calls[1] += 1
        return 3*x if sp.issparse(x) else sp.csr_matrix(3*x)
    def inv(x, factor): return (x.toarray() if sp.issparse(x) else x)/factor
    def build(code):
        if code == 0: return 'passthrough'
        if code in (1, 2):
            return FunctionTransformer(dd if code == 1 else ss,
                inverse_func=lambda x: inv(x, 2 if code == 1 else 3),
                check_inverse=False, feature_names_out='one-to-one')
        if code == 3: return StandardScaler(with_mean=False)
        if code == 4: return MaxAbsScaler()
        if code == 5: return VarianceThreshold()
        if code == 6: return Pipeline([('encode', build(2)), ('scale', build(3))])
        if code == 7: return FeatureUnion([('nested', build(6)), ('raw', 'passthrough')])
        if code == 8: return ColumnTransformer([('nested', build(6), [0, 2])], remainder='passthrough', sparse_threshold=1)
        raise AssertionError(code)
    tail = {0: lambda: 'passthrough', 1: lambda: Ridge(alpha=.2, solver='lsqr', tol=1e-10),
            2: lambda: LogisticRegression(C=.7, solver='lbfgs', tol=1e-10, max_iter=300),
            3: DummyRegressor, 4: DummyClassifier,
            5: lambda: KNeighborsRegressor(n_neighbors=3, algorithm='brute'),
            6: lambda: KNeighborsClassifier(n_neighbors=3, algorithm='brute'),
            7: lambda: KernelRidge(alpha=.3, kernel='linear'),
            8: lambda: MultinomialNB(alpha=.7)}[c['tail']]()
    model = Pipeline([('a', build(c['first'])), ('b', build(c['second'])), ('final', tail)])
    sx, sq, yr, yi, ym, im, weights = fixture(c)
    x = sx if c['input'] else sx.toarray(); q = sq if c['query'] else sq.toarray()
    empty = np.empty((0, 0)); pred = proba = decision = back = empty; scores = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['task'] == 0:
            if c['operation'] == 0: train = model.fit_transform(x)
            else: model.fit(x); train = model.transform(x)
            prefix = model
        else:
            y = {1: yr, 2: yi, 3: ym, 4: im}[c['task']]
            kwargs = dict(final__sample_weight=weights) if c['weighted'] else {}
            model.fit(x, y, **kwargs); prefix = model[:-1]; train = prefix.transform(x)
        query = prefix.transform(q)
        if c['task']:
            pred = model.predict(q)
            if pred.ndim == 1: pred = pred[:, None]
            if c['task'] == 2: proba = model.predict_proba(q)
            if c['task'] == 4: proba = np.hstack(model.predict_proba(q))
            if c['tail'] == 2: decision = model.decision_function(q)[:, None]
            score_x = sx if c['query'] else sx.toarray()
            if c['operation'] != 2: scores = [model.score(score_x, y, sample_weight=weights)]
        if c['inverse']: back = prefix.inverse_transform(train)
        names = list(prefix.get_feature_names_out([f'x{i}' for i in range(4)]))
    return dict(metadata=[4, *calls, len(names)], names=names,
                matrices=[matrices(v) for v in [train, query, back, pred, proba, decision]], scores=scores)


def encode(c):
    x, q, yr, yi, ym, im, weights = fixture(c)
    fields = [12, 4, 3, x.nnz, q.nnz] + [c[k] for k in
        ['input', 'query', 'layout', 'first', 'second', 'tail', 'task', 'weighted', 'operation', 'inverse']]
    lines = [' '.join(map(str, fields))]
    for v in [x, q]:
        lines += [' '.join(map(str, v.indptr+1)), ' '.join(map(str, v.indices+1)),
                  ' '.join(format(a, '.17g') for a in v.data)]
    for v in [yr, yi, ym.T.ravel(), im.T.ravel(), weights]:
        lines.append(' '.join(format(a, '.17g') for a in v))
    return '\n'.join(lines)+'\n'


def parse(lines, i):
    meta = list(map(int, lines[i].split())); i += 1
    names = lines[i:i+meta[-1]]; i += meta[-1]; values = []
    for _ in range(6):
        values.append(dict(shape=list(map(int, lines[i].split())),
            indptr=list(map(int, lines[i+1].split())), indices=list(map(int, lines[i+2].split())),
            data=list(map(float, lines[i+3].split())))); i += 4
    scores = list(map(float, lines[i].split())); i += 1
    return dict(metadata=meta, names=names, matrices=values, scores=scores), i


def compare(native, source, c):
    failures = []
    if native['metadata'] != source['metadata']: failures.append('metadata')
    if native['names'] != source['names']: failures.append('names')
    for index, (a, b) in enumerate(zip(native['matrices'], source['matrices'])):
        if any(a[k] != b[k] for k in ['shape', 'indptr', 'indices']): failures.append(f'storage:{index}')
        # Transformer results use the established mixed-composition contract.
        # Iterative LogisticRegression results retain a separate solver tolerance.
        rtol, atol = (2e-7, 2e-9) if index >= 3 and c['tail'] == 2 else (3e-10, 1e-12)
        if len(a['data']) != len(b['data']) or not np.allclose(a['data'], b['data'], rtol=rtol, atol=atol, equal_nan=True):
            failures.append(f'data:{index}')
        if index == 3 and c['task'] in (2, 4) and a['data'] != b['data']: failures.append('labels')
    if not np.allclose(native['scores'], source['scores'], rtol=2e-7 if c['tail'] == 2 else 3e-10, atol=2e-9 if c['tail'] == 2 else 1e-12):
        failures.append('scores')
    return failures


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root/'validation/compare_union_mixed.py', root/'app/reference_pipeline_mixed_driver.f90',
             a.executable, Path(sys.executable), Path(sklearn.pipeline.__file__)]
    paths += list(root.glob('src/*.f90'))
    frozen = {str(p.resolve()): sha(p) for p in paths}
    records = []
    for c in configurations():
        try: records.append(dict(config=c, source=source(c)))
        except (ValueError, TypeError) as e:
            records.append(dict(config=c, source_error=str(e), source_error_type=type(e).__name__))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records, inputs_sha256=frozen), indent=2)+'\n')
    accepted = [r for r in records if 'source' in r]
    p = subprocess.run([str(a.executable.resolve())], input=''.join(encode(r['config']) for r in accepted), capture_output=True, text=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout)
    a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures = []; i = 0
    if p.returncode: failures.append(dict(returncode=p.returncode, stderr=p.stderr[-4000:]))
    else:
        lines = p.stdout.splitlines()
        for number, r in enumerate(records):
            if 'source' not in r:
                rejection = subprocess.run([str(a.executable.resolve())], input=encode(r['config']), capture_output=True, text=True)
                r.update(returncode=rejection.returncode, stdout=rejection.stdout, stderr=rejection.stderr)
                if r['config']['weighted'] and r['config']['tail'] in (5, 6):
                    assert "unexpected keyword argument 'sample_weight'" in r['source_error']
                    expected = (['voting base has no native weighted fit',
                                 'kneighbors_regressor CSR fit does not accept sample_weight',
                                 'KNeighborsRegressor fit does not accept sample_weight'] if r['config']['tail'] == 5
                                else ['KNeighborsClassifier fit has no sample_weight'])
                else:
                    assert r['config']['task'] == 4 and r['config']['operation'] != 2
                    assert 'multiclass-multioutput' in r['source_error']
                    expected = ['subset metrics reject multioutput targets']
                r['native_error_expected'] = expected
                r['native_error_observed'] = bool(rejection.returncode) and any(s in rejection.stdout for s in expected)
                if not r['native_error_observed'] or any(s in rejection.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error']):
                    failures.append(dict(index=number, rejection=True))
                continue
            r['native'], i = parse(lines, i)
            differences = compare(r['native'], r['source'], r['config'])
            if differences: failures.append(dict(index=number, differences=differences))
        assert i == len(lines), (i, len(lines))
    assert frozen == {p: sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records), accepted=len(accepted), rejected=len(records)-len(accepted),
        records=records, failures=failures, inputs_sha256=frozen,
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)), indent=2)+'\n')
    print('Mixed Pipeline:', len(records), 'configurations;', len(failures), 'failures', failures[:10], flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__': main()
