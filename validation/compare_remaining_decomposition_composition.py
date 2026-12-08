"""Compare all remaining decomposition composition routes with sklearn 1.6.1."""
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
from sklearn.decomposition import (IncrementalPCA, NMF, MiniBatchNMF, LatentDirichletAllocation,
    SparsePCA, MiniBatchSparsePCA, DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder)
from sklearn.linear_model import Ridge
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler


def fixtures():
    for scenario, kind, variant, limit, k in itertools.product(range(5), range(9), range(4), [1, 4, 25], [1, 2]):
        for storage in range(2) if kind < 4 else [0]:
            yield dict(scenario=scenario, kind=kind, variant=variant, limit=limit,
                       k=k, storage=storage, weighted=int(scenario in (1, 4) and variant % 2 == 1))


def arrays():
    rng = np.random.RandomState(619)
    x, q = rng.uniform(.1, 2, size=(17, 3)), rng.uniform(.1, 2, size=(3, 3))
    x[::3, 1] = 0
    y = np.column_stack((1 + 2*x[:, 0] - x[:, 1], x[:, 2] + .2*x[:, 0]))
    weights = np.linspace(0, 2, 17)
    return x, q, y, weights


def request(c):
    header = [17, 3] + [c[k] for k in ('scenario', 'kind', 'variant', 'limit', 'k', 'storage', 'weighted')]
    return ' '.join(map(str, header)) + '\n' + ''.join(
        ' '.join(format(v, '.17g') for v in a.ravel(order='F')) + '\n' for a in arrays())


def source(c):
    x, q, y, weights = arrays()
    if c['storage']:
        x, q = csr_matrix(x), csr_matrix(q)
    kind, variant, scenario = c['kind'], c['variant'], c['scenario']
    k, limit = c['k'], c['limit']
    width = 2 if scenario >= 3 else 3
    if kind == 0:
        reducer = IncrementalPCA(n_components=k, batch_size=7 if variant < 2 else 17, whiten=bool(variant % 2))
    elif kind == 1:
        reducer = NMF(n_components=k, max_iter=limit, random_state=0, tol=1e-4,
                      init='nndsvda' if variant == 3 else 'random', solver='cd' if variant % 2 else 'mu',
                      beta_loss=1 if variant == 2 else 2)
    elif kind == 2:
        reducer = MiniBatchNMF(n_components=k, max_iter=limit, random_state=0, init='random', batch_size=7,
                              beta_loss=1 if variant % 2 else 2, tol=0, max_no_improvement=None,
                              transform_max_iter=5, fresh_restarts=variant >= 2, fresh_restarts_max_iter=3)
    elif kind == 3:
        reducer = LatentDirichletAllocation(n_components=k, max_iter=limit, random_state=0, batch_size=7,
                    max_doc_update_iter=15, learning_method='online' if variant % 2 else 'batch',
                    doc_topic_prior=.2 if variant >= 2 else None, topic_word_prior=.3 if variant >= 2 else None)
    elif kind == 4:
        reducer = SparsePCA(n_components=k, max_iter=limit, random_state=0, alpha=.7 if variant >= 2 else .2,
                            ridge_alpha=.03, method='cd' if variant % 2 else 'lars')
    elif kind == 5:
        reducer = MiniBatchSparsePCA(n_components=k, max_iter=limit, random_state=0, alpha=.2, ridge_alpha=.03,
                    method='cd' if variant % 2 else 'lars', batch_size=7, tol=0, max_no_improvement=None,
                    shuffle=variant < 2)
    elif kind in (6, 7):
        options = dict(n_components=k, max_iter=limit, random_state=0, alpha=.2, transform_alpha=.1,
                       fit_algorithm='cd' if variant % 2 else 'lars',
                       transform_algorithm='lasso_cd' if variant >= 2 else 'threshold')
        if kind == 6:
            reducer = DictionaryLearning(**options)
        else:
            reducer = MiniBatchDictionaryLearning(**options, batch_size=7, tol=0, max_no_improvement=None)
    else:
        dictionary = np.array([[np.sin((i+1)*3+j+1)+.1*(i+1) for j in range(width)] for i in range(k)])
        reducer = SparseCoder(dictionary=dictionary, transform_alpha=.1, transform_n_nonzero_coefs=1,
                             transform_algorithm='lasso_cd' if variant % 2 else 'threshold', split_sign=variant >= 2)
    predict = np.empty(0)
    inverse = np.empty(0)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        if scenario in (0, 1):
            model = Pipeline([('scale', StandardScaler(with_mean=False)), ('reduce', reducer)]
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
        can_inverse = scenario == 0 and kind in (0, 1, 2, 4, 5)
        if can_inverse:
            inverse = model.inverse_transform(query)
        names = model.get_feature_names_out().tolist()
    dense = lambda a: (a.toarray() if issparse(a) else a).ravel(order='F').tolist()
    return dict(metadata=[fit.shape[1], query.shape[1], len(names), int(issparse(fit)), int(issparse(query)), int(can_inverse)],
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
    files = [Path(__file__), args.executable, root/'app/reference_remaining_decomposition_composition_driver.f90']
    files += [root/'src'/('sklearn_'+name+'.f90') for name in
              ('dictionary', 'decomposition', 'minibatch_nmf', 'lda', 'incremental_pca', 'feature_composition', 'pipeline')]
    official = Path(sklearn.__file__).parent
    files += [official/p for p in ('decomposition/_dict_learning.py', 'decomposition/_sparse_pca.py', 'decomposition/_incremental_pca.py',
              'decomposition/_nmf.py', 'decomposition/_lda.py', 'pipeline.py', 'compose/_column_transformer.py')]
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
        native['names'] = [next(rows).strip() for _ in range(native['metadata'][2])]
        for field in ('prediction', 'inverse'):
            native[field] = np.fromstring(next(rows), sep=' ').tolist()
        differences = []
        for field in ('metadata', 'names', 'fit', 'train', 'query', 'prediction', 'inverse'):
            a, b = native[field], want[field]
            absolute = 3e-8
            relative = 3e-7 if c['kind'] == 1 else 3e-8
            passed = a == b if field in ('metadata', 'names') else len(a) == len(b) and np.allclose(
                a, b, atol=absolute, rtol=relative, equal_nan=True)
            if not passed:
                differences.append(field)
        records.append(dict(config=c, native=native, source=want, differences=differences))
    assert proc.returncode == 0 and next(rows, None) is None, (proc.returncode, proc.stderr)
    assert frozen == {p: sha(p) for p in frozen}
    failures = [i for i, r in enumerate(records) if r['differences']]
    args.report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        records=records, inputs_sha256=frozen, input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)), indent=2)+'\n')
    print('Remaining decomposition composition:', len(records), 'configurations;', len(failures), 'strict failures')
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
