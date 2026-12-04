"""Dense/CSR PCA solver dispatch, spectra, projections and probability methods."""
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
import scipy
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
import sklearn
import sklearn.decomposition._pca as source
import sklearn.decomposition._base as base_source
import sklearn.utils._arpack as initial_source
import sklearn.utils.sparsefuncs as moments_source
import sklearn.utils.sparsefuncs_fast as moments_binary
import scipy.sparse.linalg._eigen._svds as svds_source
import scipy.linalg._flapack as lapack_binary
from scipy.sparse.linalg._eigen.arpack import _arpack


def fixtures():
    for shape, seed, scheme, solver, white in itertools.product(
            [(8, 3), (33, 7), (7, 13), (80, 32), (257, 21), (23, 4)],
            [0, 7], range(3), range(3), range(2)):
        yield dict(shape=shape, seed=seed, scheme=scheme, solver=solver, white=white,
                   k=2, mode=0, fraction=.8, operation=(seed+scheme+white) % 2,
                   dense_fit=0, dense_query=scheme % 2, tol=0., data='normal')
    for shape, seed, k, white in itertools.product([(33, 7), (7, 13), (80, 32)], [0, 7], [0, 1, 2], range(2)):
        yield dict(shape=shape, seed=seed, scheme=0, solver=1, white=white, k=k,
                   mode=0, fraction=.8, operation=1, dense_fit=1, dense_query=white, tol=1e-10, data='normal')
    for mode, seed, white in itertools.product([1, 2, 3], [0, 7], range(2)):
        yield dict(shape=(120, 7), seed=seed, scheme=1, solver=2, white=white,
                   k=0, mode=mode, fraction=.8, operation=1, dense_fit=0, dense_query=white, tol=0., data='normal')
    for solver, mode, k in [(0, 0, 0), (1, 0, 0), (2, 3, 0)]:
        yield dict(shape=(17, 5), seed=0, scheme=0, solver=solver, white=0, k=k,
                   mode=mode, fraction=.8, operation=1, dense_fit=0, dense_query=0, tol=0., data='zero')
    base = dict(shape=(17, 5), seed=0, scheme=0, solver=1, white=0, k=2,
                mode=0, fraction=.8, operation=1, dense_fit=0, dense_query=0, tol=0., data='normal')
    for change in [dict(k=5), dict(k=6), dict(k=-1), dict(mode=1), dict(mode=2), dict(mode=3),
                   dict(tol=-1.), dict(solver=3), dict(solver=4), dict(shape=(17, 1), k=0),
                   dict(shape=(1, 5), k=0), dict(data='nan'), dict(data='inf'),
                   dict(data='query_nan'), dict(data='query_inf'),
                   dict(data='query_nan', dense_query=1), dict(data='query_inf', dense_query=1)]:
        yield {**base, **change}


def raw_storage(matrix, scheme):
    if scheme == 0:
        return matrix
    indices, values, ptr = [], [], [0]
    for i in range(matrix.shape[0]):
        entries = list(zip(matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]],
                           matrix.data[matrix.indptr[i]:matrix.indptr[i+1]]))
        for col, value in reversed(entries):
            if scheme == 2:
                indices.extend([col, col, (col+1) % matrix.shape[1]])
                values.extend([.25*value, .75*value, 0.])
            else:
                indices.append(col); values.append(value)
        ptr.append(len(values))
    return csr_matrix((values, indices, ptr), shape=matrix.shape)


def run(executable, report, limit=None):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__),
        *[Path(m.__file__) for m in [source, base_source, initial_source, moments_source,
                                    moments_binary, svds_source, lapack_binary, _arpack]]]}
    cases = list(fixtures())
    if limit is not None:
        cases = cases[:limit]
    checks, failures = [], []
    with tempfile.TemporaryDirectory(prefix='fsklearn-pca-inputs-') as tmp:
        file = Path(tmp)/'input.txt'
        for number, c in enumerate(cases):
            n, p = c['shape']; m = 5
            rng = np.random.RandomState(123+c['seed'])
            x = rng.normal(size=(n, p))*np.linspace(.5, 3., p)
            x[rng.uniform(size=x.shape) < .55] = 0
            for j in range(min(n, p)):
                x[j, j] = 3+j*.13
            q = rng.normal(size=(m, p)); q[rng.uniform(size=q.shape) < .5] = 0
            if c['data'] == 'zero':
                x[:] = 0
            if c['data'] == 'nan':
                x[0, 0] = np.nan
            if c['data'] == 'inf':
                x[0, 0] = np.inf
            if c['data'] == 'query_nan':
                q[0, 0] = np.nan
            if c['data'] == 'query_inf':
                q[0, 0] = np.inf
            raw = raw_storage(csr_matrix(x), c['scheme']); query = raw_storage(csr_matrix(q), c['scheme'])
            fit_x = raw.toarray() if c['dense_fit'] else raw
            query_x = query.toarray() if c['dense_query'] else query
            component = c['k'] or None
            if c['mode'] == 1:
                component = c['fraction']
            elif c['mode'] == 2:
                component = 'mle'
            elif c['mode'] == 3:
                component = 0
            solver = ['auto', 'arpack', 'covariance_eigh', 'full', 'randomized'][c['solver']]
            model = PCA(n_components=component, svd_solver=solver, whiten=bool(c['white']),
                        random_state=c['seed'], tol=c['tol'])
            source_error = None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    if c['operation']:
                        z = model.fit_transform(fit_x)
                    else:
                        model.fit(fit_x); z = model.transform(raw)
                    projection = model.transform(query_x)
                    inverse = model.inverse_transform(projection if c['dense_query'] else csr_matrix(projection))
                    covariance = model.get_covariance()
                except Exception as exc:
                    source_error = str(exc)
            probability = source_error is None and n > p and c['data'] == 'normal'
            if probability:
                precision = model.get_precision(); scores = model.score_samples(query.toarray()); score = model.score(query.toarray())
            header = [n, p, m, c['k'], c['mode'], c['solver'], c['white'], c['seed'],
                      c['tol'], c['fraction'], c['operation'], c['dense_fit'], c['dense_query'], int(probability), raw.nnz, query.nnz]
            lines = [' '.join(map(str, header))]
            for a in [raw, query]:
                lines.append(' '.join(map(str, a.indptr+1)))
                if a.nnz:
                    lines.append(' '.join(map(str, a.indices+1))); lines.append(' '.join(map(str, a.data)))
            file.write_text('\n'.join(lines)+'\n')
            native = subprocess.run([str(executable), str(file)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            errors = []
            if source_error is not None:
                rejected = native.returncode != 0 and 'fscikit-learn:' in native.stdout+native.stderr
                if not rejected:
                    errors.append('Source rejection lacks controlled native rejection')
                checks.append(dict(case=number, config=c, paired_rejection=rejected,
                                   source_error=source_error, errors=errors))
            elif native.returncode:
                errors.append('native failure: '+(native.stdout+native.stderr)[-1500:])
                checks.append(dict(case=number, config=c, errors=errors))
            else:
                rows = iter(native.stdout.splitlines()); meta = next(rows).split()
                if meta[0] != model._fit_svd_solver or list(map(int, meta[1:4])) != [n, p, model.n_components_]:
                    errors.append('fitted metadata')
                if not np.isclose(float(meta[4]), model.noise_variance_, rtol=3e-7, atol=3e-10, equal_nan=True):
                    errors.append('noise variance')
                outputs = dict(mean=model.mean_, components=model.components_, singular=model.singular_values_,
                               variance=model.explained_variance_, ratio=model.explained_variance_ratio_,
                               fit_projection=z, query_projection=projection, inverse=inverse, covariance=covariance)
                if probability:
                    outputs.update(precision=precision, score_samples=scores, score=np.array([score]))
                for name, expected in outputs.items():
                    actual = np.fromstring(next(rows), sep=' ')
                    expected = np.asarray(expected).ravel(order='F')
                    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=3e-7, atol=3e-10, equal_nan=True):
                        errors.append(name)
                if list(rows):
                    errors.append('unexpected output')
                checks.append(dict(case=number, config=c, errors=errors))
            if errors:
                failures.append(checks[-1])
    assert frozen == {p: sha(p) for p in frozen}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(cases), checks=checks, failures=failures,
        successful=sum('paired_rejection' not in c for c in checks),
        paired_rejections=sum(c.get('paired_rejection', False) for c in checks),
        sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__, inputs_sha256=frozen), indent=2)+'\n')
    print('Sparse/dense ARPACK PCA:', len(cases), 'cases;', len(failures), 'failures', flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report, a.limit))
