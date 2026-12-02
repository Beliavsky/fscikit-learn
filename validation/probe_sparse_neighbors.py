"""Inspect source sparse neighbor routing, raw CSR storage and query behavior."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.metrics._pairwise_distances_reduction import ArgKmin
from sklearn.neighbors import (NearestNeighbors, KNeighborsRegressor, KNeighborsClassifier,
                               RadiusNeighborsRegressor, RadiusNeighborsClassifier)
from compare_sparse_multioutput import feature_input


def storage(matrix):
    return [a.copy() for a in [matrix.data, matrix.indices, matrix.indptr]]


def unchanged(matrix, saved):
    return all(np.array_equal(a, b) for a, b in zip(storage(matrix), saved))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    dense = np.array([[0., 0., 1., 0.], [1., 0., 0., 2.], [0., 2., 0., 1.],
                      [1., 1., 0., 0.], [0., 0., 1., 0.], [3., 0., 2., 0.], [0., 2., 1., 1.]])
    query = np.array([[0., 0., 1., 0.], [1., 1., 1., 0.], [0., 0., 0., 0.]])
    labels = np.array([0, 1, 1, 0, 1, 0, 1])
    target = dense @ np.array([1., -2., .5, 3.])
    records = []
    for name in ['nearest', 'knr', 'knc', 'rnr', 'rnc']:
        for metric in ['euclidean', 'manhattan', 'cosine']:
            for algorithm in ['auto', 'brute', 'kd_tree']:
                for layout in [0, 1]:
                    x = feature_input(dense, dict(sparse_layout=layout)); saved_x = storage(x)
                    common = dict(metric=metric, algorithm=algorithm)
                    model = {'nearest': lambda: NearestNeighbors(n_neighbors=2, radius=2., **common),
                             'knr': lambda: KNeighborsRegressor(n_neighbors=2, weights='distance', **common),
                             'knc': lambda: KNeighborsClassifier(n_neighbors=2, weights='distance', **common),
                             'rnr': lambda: RadiusNeighborsRegressor(radius=2., weights='distance', **common),
                             'rnc': lambda: RadiusNeighborsClassifier(radius=2., weights='distance',
                                                                      outlier_label='most_frequent', **common)}[name]()
                    row = dict(family=name, metric=metric, algorithm=algorithm, layout=layout)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        try:
                            model.fit(x, target if name.endswith('r') else labels)
                        except (ValueError, TypeError) as error:
                            row.update(accepted=False, error=type(error).__name__, message=str(error))
                        else:
                            row.update(accepted=True, fit_method=model._fit_method,
                                       effective_metric=model.effective_metric_,
                                       training_canonical=bool(model._fit_X.has_canonical_format),
                                       training_sorted=bool(model._fit_X.has_sorted_indices),
                                       training_nnz=model._fit_X.nnz, queries=[])
                            assert model._fit_method == 'brute'
                            assert unchanged(model._fit_X, saved_x)
                            for kind in ['self', 'dense', 'csr']:
                                q = None if kind == 'self' else query.copy() if kind == 'dense' else feature_input(
                                    query, dict(sparse_layout=layout))
                                saved_q = storage(q) if kind == 'csr' else None
                                response = dict(kind=kind)
                                try:
                                    if name in ['rnr', 'rnc']:
                                        distances, indices = model.radius_neighbors(q, radius=2., sort_results=True)
                                        graph = model.radius_neighbors_graph(q, radius=2., mode='distance', sort_results=True)
                                        response.update(distances=[a.tolist() for a in distances],
                                                        indices=[a.tolist() for a in indices], graph_nnz=graph.nnz)
                                    else:
                                        distances, indices = model.kneighbors(q, n_neighbors=2)
                                        graph = model.kneighbors_graph(q, n_neighbors=2, mode='distance')
                                        response.update(distances=distances.tolist(), indices=indices.tolist(),
                                                        graph_nnz=graph.nnz,
                                                        argkmin=bool(ArgKmin.is_usable_for(
                                                            model._fit_X if q is None else q, model._fit_X, metric)))
                                    if kind != 'self' and name != 'nearest':
                                        response['prediction'] = model.predict(q).tolist()
                                except (ValueError, TypeError, AttributeError) as error:
                                    response.update(error=type(error).__name__, message=str(error))
                                if saved_q is not None:
                                    response['input_preserved'] = unchanged(q, saved_q)
                                row['queries'].append(response)
                        row['warnings'] = [str(w.message) for w in caught]
                    row['input_preserved'] = unchanged(x, saved_x)
                    records.append(row)
    # A wholly empty CSR query takes a different source Manhattan route.
    # Record observable fitted-storage changes as well as caller preservation.
    special = []
    for metric in ['euclidean', 'manhattan', 'cosine']:
        raw = feature_input(dense, dict(sparse_layout=1)); saved = storage(raw)
        model = NearestNeighbors(n_neighbors=2, metric=metric).fit(raw)
        saved_fit = storage(model._fit_X)
        distances, indices = model.kneighbors(csr_matrix((1, dense.shape[1])))
        special.append(dict(case='empty_csr_query', metric=metric,
                            fitted_storage_preserved=unchanged(model._fit_X, saved_fit),
                            input_preserved=unchanged(raw, saved),
                            fitted_canonical_after=bool(model._fit_X.has_canonical_format),
                            distances=distances.tolist(), indices=indices.tolist()))
    distances = np.abs(np.arange(4)[:, None]-np.arange(4)[None, :]).astype(float)
    for keep_diagonal in [False, True]:
        graph = csr_matrix(distances)
        if keep_diagonal:
            graph.setdiag(0)
        saved = storage(graph)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = NearestNeighbors(n_neighbors=2, metric='precomputed').fit(graph)
            d, ids = model.kneighbors()
        special.append(dict(case='precomputed_diagonal', stored_diagonal=keep_diagonal,
                            input_preserved=unchanged(graph, saved),
                            distances=d.tolist(), indices=ids.tolist()))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    base = Path(sklearn.__file__).parent/'neighbors/_base.py'
    result = dict(verified=True, sklearn=sklearn.__version__, scipy=scipy.__version__,
                  source_sha256=sha(base), probe_sha256=sha(__file__), records=records, special=special)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=True)+'\n')
    print(len(records), 'sparse neighbor routing workflows recorded;',
          sum(row['accepted'] for row in records), 'fits accepted')


if __name__ == '__main__':
    main()
