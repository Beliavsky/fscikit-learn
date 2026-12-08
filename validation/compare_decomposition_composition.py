"""Compare composed ICA, factor-analysis and kernel-PCA with sklearn 1.6.1."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import warnings

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix, issparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import FactorAnalysis, FastICA, KernelPCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler


def fixtures():
    for scenario, kind, variant, limit, k in itertools.product(range(5), range(3), range(6), [1, 4, 25], [1, 2]):
        if kind == 2 and (variant >= 3 or limit != 1):
            continue
        for storage in range(2) if kind == 2 else [0]:
            yield dict(scenario=scenario, kind=kind, variant=variant, limit=limit,
                       k=k, storage=storage, weighted=int(scenario in (1, 4) and variant % 2 == 1))


def arrays():
    rng = np.random.RandomState(619)
    x, q = rng.normal(size=(31, 3)), rng.normal(size=(3, 3))
    x[::3, 1] = 0
    y = np.column_stack((1 + 2*x[:, 0] - x[:, 1], x[:, 2] + .2*x[:, 0]))
    weights = np.linspace(0, 2, 31)
    return x, q, y, weights


def request(c):
    header = [31, 3] + [c[k] for k in ('scenario', 'kind', 'variant', 'limit', 'k', 'storage', 'weighted')]
    return ' '.join(map(str, header)) + '\n' + ''.join(
        ' '.join(format(v, '.17g') for v in a.ravel(order='F')) + '\n' for a in arrays())


def source(c):
    x, q, y, weights = arrays()
    if c['storage']:
        x, q = csr_matrix(x), csr_matrix(q)
    kind, variant, scenario = c['kind'], c['variant'], c['scenario']
    if kind == 0:
        reducer = FactorAnalysis(n_components=c['k'], max_iter=c['limit'], random_state=0,
                                 svd_method=['lapack', 'randomized'][variant % 2],
                                 rotation=[None, 'varimax', 'quartimax'][(variant//2) % 3])
    elif kind == 1:
        width = 2 if scenario >= 3 else 3
        whiten = ['unit-variance', 'arbitrary-variance', False][variant//2]
        count = c['k'] if whiten else width
        start = np.eye(count) + .03*np.arange(count*count).reshape(count, count)
        reducer = FastICA(n_components=c['k'], max_iter=c['limit'], random_state=0,
                          algorithm=['parallel', 'deflation'][variant % 2], whiten=whiten, w_init=start)
    else:
        reducer = KernelPCA(n_components=c['k'], kernel='rbf', gamma=.4, random_state=0,
                            eigen_solver=['dense', 'randomized', 'arpack'][variant],
                            fit_inverse_transform=scenario == 0 and not c['storage'])
    predict = np.empty(0)
    inverse = np.empty(0)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        if scenario in (0, 1):
            model = Pipeline([('scale', StandardScaler(with_mean=not c['storage'])), ('reduce', reducer)]
                             + ([('tail', Ridge(alpha=.3))] if scenario == 1 else []))
        elif scenario == 2:
            model = FeatureUnion([('reduce', reducer), ('raw', 'passthrough')],
                                 transformer_weights={'reduce': 1.3, 'raw': -.25})
        else:
            model = ColumnTransformer([('reduce', reducer, [2, 0])], remainder='passthrough')
            if scenario == 4:
                model = Pipeline([('columns', model), ('tail', Ridge(alpha=.3))])
        if scenario in (1, 4):
            model.fit(x, y, **({'tail__sample_weight': weights} if c['weighted'] else {}))
            predict = model.predict(q)
            model = model[:-1]
            fit = model.transform(x)
        else:
            fit = model.fit_transform(x)
        train, query = model.transform(x), model.transform(q)
        can_inverse = scenario == 0 and kind != 0 and (kind != 2 or not c['storage'])
        if can_inverse:
            inverse = model.inverse_transform(query)
        names = model.get_feature_names_out().tolist()
    dense = lambda a: (a.toarray() if issparse(a) else a).ravel(order='F').tolist()
    return dict(metadata=[fit.shape[1], int(issparse(fit)), int(issparse(query)), int(can_inverse)],
                fit=dense(fit), train=dense(train), query=dense(query), names=names,
                prediction=dense(predict), inverse=dense(inverse), warnings=[str(n.message) for n in notes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    assert (sklearn.__version__, np.__version__, scipy.__version__) == ('1.6.1', '2.2.6', '1.15.3')
    root = Path(__file__).resolve().parents[1]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = [Path(__file__), args.executable, root/'app/reference_decomposition_composition_driver.f90']
    files += [root/'src'/('sklearn_'+name+'.f90') for name in
              ('fast_ica', 'factor_analysis', 'kernel_pca', 'feature_composition', 'pipeline')]
    official = Path(sklearn.__file__).parent
    files += [official/p for p in ('decomposition/_fastica.py', 'decomposition/_factor_analysis.py',
              'decomposition/_kernel_pca.py', 'pipeline.py', 'compose/_column_transformer.py')]
    frozen = {str(p.resolve()): sha(p) for p in files}
    cases = list(fixtures())
    expected = [source(c) for c in cases]
    payload = ''.join(request(c) for c in cases)
    proc = subprocess.run([str(args.executable)], input=payload, text=True, capture_output=True)
    args.report.with_suffix('.stdout').write_text(proc.stdout)
    args.report.with_suffix('.stderr').write_text(proc.stderr)
    rows = iter(proc.stdout.splitlines())
    records = []
    for number, (c, want) in enumerate(zip(cases, expected), 1):
        header = next(rows, None)
        assert header == f'CASE {number}', (number, header, proc.returncode, proc.stderr[-2000:])
        native = dict(metadata=list(map(int, next(rows).split())))
        for field in ('fit', 'train', 'query'):
            native[field] = np.fromstring(next(rows), sep=' ').tolist()
        native['names'] = [next(rows).strip() for _ in range(native['metadata'][0])]
        for field in ('prediction', 'inverse'):
            native[field] = np.fromstring(next(rows), sep=' ').tolist()
        differences = []
        for field in ('metadata', 'names', 'fit', 'train', 'query', 'prediction', 'inverse'):
            a, b = native[field], want[field]
            tolerance = 3e-7 if c['kind'] == 2 else 3e-6
            passed = a == b if field in ('metadata', 'names') else len(a) == len(b) and np.allclose(
                a, b, atol=tolerance, rtol=tolerance, equal_nan=True)
            if not passed:
                differences.append(field)
        records.append(dict(config=c, native=native, source=want, differences=differences))
    assert proc.returncode == 0 and next(rows, None) is None, (proc.returncode, proc.stderr)
    assert frozen == {p: sha(p) for p in frozen}
    failures = [i for i, r in enumerate(records) if r['differences']]
    args.report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        records=records, inputs_sha256=frozen, input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)), indent=2)+'\n')
    print('Decomposition composition:', len(records), 'configurations;', len(failures), 'strict failures')
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
