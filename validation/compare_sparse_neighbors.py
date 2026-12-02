"""Source nearest-neighbor CSR storage, mixed queries and graph differential tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from compare_sparse_multioutput import feature_input

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sparse(values, kind):
    if kind == 2:
        return feature_input(values, dict(sparse_layout=1))
    if kind == 3:
        n, p = values.shape
        return csr_matrix((values.ravel(), np.tile(np.arange(p), n), np.arange(n+1)*p), shape=values.shape)
    return csr_matrix(values)


def fixtures(seed):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(11, 4)); features[rng.random(features.shape)<.35] = 0
    features[4] = features[0]
    queries = rng.normal(size=(5, 4)); queries[0] = features[0]; queries[-1] = 0
    points = rng.normal(size=(11, 3)); qpoints = rng.normal(size=(5, 3))
    for metric in range(8):
        x, q = features, queries
        if metric == 3:
            x = np.linalg.norm(points[:, None]-points[None, :], axis=2)
            q = np.linalg.norm(qpoints[:, None]-points[None, :], axis=2)
        for algorithm in range(4):
            for training in [0, 1, 2, 3]:
                for query in ([2, 3] if training == 0 else [0, 1, 2, 3, 4]):
                    yield x, q, dict(seed=seed, metric=metric, algorithm=algorithm, training=training,
                                     query=query, k=3, radius=1.75, sorted=(query+training)%2, mutate=False)
    for query in [1, 2, 3]:
        yield features, queries, dict(seed=seed, metric=1, algorithm=1, training=2,
                                      query=query, k=3, radius=1.75, sorted=1, mutate=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--results-dir', required=True, type=Path)
    parser.add_argument('--seed', action='append', type=int)
    args = parser.parse_args(); args.results_dir.mkdir(parents=True, exist_ok=True)
    executable = args.executable.resolve(); digest = sha(executable)
    checks, rejected = [], []
    count = 0
    for seed in args.seed or [0, 7, 42, 2026, 314159]:
        for x, q, cfg in fixtures(seed):
            n, p = x.shape; m = q.shape[0]
            data, output = args.results_dir/'neighbors_input.txt', args.results_dir/'neighbors_actual.txt'
            with data.open('w') as stream:
                stream.write(' '.join(map(str, [n, p, m, cfg['k'], cfg['training'], cfg['query'],
                    cfg['metric'], cfg['algorithm'], cfg['radius'], cfg['sorted'], int(cfg['mutate'])]))+'\n')
                np.savetxt(stream, x, fmt='%.17g'); np.savetxt(stream, q, fmt='%.17g')
            metric = ['euclidean', 'manhattan', 'cosine', 'precomputed', 'minkowski', 'minkowski', 'minkowski', 'minkowski'][cfg['metric']]
            power = {4:1, 5:2, 6:3, 7:np.inf}.get(cfg['metric'], 2)
            algorithm = ['auto', 'brute', 'kd_tree', 'ball_tree'][cfg['algorithm']]
            train = x.copy() if cfg['training'] == 0 else sparse(x, cfg['training'])
            query = None if cfg['query'] == 0 else q.copy() if cfg['query'] == 1 else sparse(q, cfg['query']-1)
            source_error = None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    model = NearestNeighbors(n_neighbors=cfg['k'], radius=cfg['radius'], metric=metric,
                                             p=power, algorithm=algorithm).fit(train)
                    if cfg['mutate']:model.kneighbors(csr_matrix((1,p)))
                    expected_d, expected_i = model.kneighbors(query)
                    expected_k = model.kneighbors_graph(query, mode='distance')
                    expected_r = model.radius_neighbors_graph(query, radius=cfg['radius'], mode='distance',
                                                              sort_results=bool(cfg['sorted']))
                except (ValueError, TypeError) as error:
                    source_error = error
            run = subprocess.run([str(executable), str(data), str(output)], cwd=ROOT, text=True, capture_output=True)
            diagnostic = run.stdout+run.stderr
            if source_error is not None:
                assert run.returncode != 0 and 'fscikit-learn:' in diagnostic, (cfg, repr(source_error), diagnostic)
                assert 'SIGFPE' not in diagnostic and 'Fortran runtime error' not in diagnostic, (cfg, diagnostic)
                rejected.append(dict(cfg, source_error=type(source_error).__name__, message=str(source_error)))
            else:
                assert run.returncode == 0, (cfg, diagnostic)
                lines = iter(output.read_text().splitlines())
                def vector(dtype=float):return np.fromstring(next(lines), sep=' ', dtype=dtype)
                def matrix(rows, dtype=float):return np.array([vector(dtype) for _ in range(rows)])
                def record(name):checks.append(dict(cfg, name=name, passed=True))
                np.testing.assert_array_equal(vector(int), [p, n])
                assert next(lines).strip() == model._fit_method
                record('metadata')
                rows = n if query is None else m
                np.testing.assert_allclose(matrix(rows), expected_d, rtol=3.e-8, atol=3.e-8, err_msg=str(cfg))
                np.testing.assert_array_equal(matrix(rows, int)-1, expected_i, err_msg=str(cfg))
                record('distances_indices')
                for name, expected in [('kneighbors_graph',expected_k), ('radius_graph',expected_r)]:
                    header = vector(int)
                    np.testing.assert_array_equal(header, [expected.shape[0], expected.shape[1], expected.nnz], err_msg=str((cfg,name)))
                    np.testing.assert_array_equal(vector(int)-1, expected.indptr, err_msg=str((cfg,name,'indptr')))
                    np.testing.assert_array_equal(vector(int)-1, expected.indices, err_msg=str((cfg,name,'indices')))
                    np.testing.assert_allclose(vector(), expected.data, rtol=3.e-8, atol=3.e-8, err_msg=str((cfg,name,'data')))
                    record(name)
                assert not list(lines)
            count += 1
        print('seed', seed, 'sparse nearest-neighbor cases passed', flush=True)
    assert sha(executable) == digest
    report = dict(verification_complete=True, sklearn=sklearn.__version__, fixtures=count,
                  checks=checks, source_rejections=rejected, executable_sha256=digest, validator_sha256=sha(__file__))
    (args.results_dir/'sparse_neighbors.json').write_text(json.dumps(report, indent=2)+'\n')
    print(count,'fixtures,',len(checks),'groups,',len(rejected),'source rejections')


if __name__ == '__main__':
    main()
