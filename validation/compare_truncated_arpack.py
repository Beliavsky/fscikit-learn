"""Source TruncatedSVD ARPACK factors, both projection routes and raw CSR moments."""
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
from sklearn.decomposition import TruncatedSVD
import sklearn
import sklearn.decomposition._truncated_svd as source
import sklearn.utils.sparsefuncs as moments_source
import sklearn.utils.sparsefuncs_fast as moments_binary
import scipy.sparse.linalg._eigen._svds as svds_source
from scipy.sparse.linalg._eigen.arpack import _arpack
from compare_pca_sparse import raw_storage


def fixtures():
    for shape, seed, scheme, dense, tol in itertools.product(
        [(8, 3), (33, 7), (7, 13), (80, 32), (129, 21), (23, 4)],
        [0, 7], range(3), range(2), [0., .001, .3]):
        yield dict(shape=shape, seed=seed, scheme=scheme, dense=dense, tol=tol,
                   k=2, query_dense=(scheme+seed) % 2, operation=(scheme+dense+seed) % 2, data='normal')
    for shape, dense, tol, last in itertools.product([(33, 7), (7, 13), (80, 32)], range(2), [0., .001], range(2)):
        yield dict(shape=shape, seed=7, scheme=0, dense=dense, tol=tol,
                   k=min(shape)-1 if last else 1, query_dense=dense, operation=1, data='normal')
    for dense, tol in itertools.product(range(2), [0., .001]):
        yield dict(shape=(32, 4), seed=7, scheme=0, dense=dense, tol=tol,
                   k=1, query_dense=dense, operation=1, data='constant')
    base = dict(shape=(17, 5), seed=0, scheme=0, dense=0, tol=0., k=2,
                query_dense=0, operation=1, data='normal')
    for change in [dict(k=0), dict(k=-1), dict(k=5), dict(k=6), dict(shape=(1, 5), k=1),
                   dict(shape=(5, 1), k=1), dict(tol=-1.), dict(tol=float('nan')),
                   dict(tol=float('inf')), dict(data='zero'), dict(data='nan'), dict(data='inf'),
                   dict(data='query_nan'), dict(data='query_inf'), dict(data='query_nan', query_dense=1)]:
        yield {**base, **change}


def run(executable, report, allow_undefined=False, limit=None):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__), Path(__file__).with_name('compare_pca_sparse.py'),
        *[Path(m.__file__) for m in [source, moments_source, moments_binary, svds_source, _arpack]]]}
    cases = list(fixtures())
    if limit is not None:
        cases = cases[:limit]
    checks, failures, source_failures = [], [], []
    with tempfile.TemporaryDirectory(prefix='fsklearn-truncated-inputs-') as tmp:
        file = Path(tmp)/'input.txt'
        for number, c in enumerate(cases):
            n, p = c['shape']; m = 5; rng = np.random.RandomState(c['seed']+731)
            x = rng.normal(size=(n, p))*np.linspace(.5, 3., p)
            x[rng.uniform(size=x.shape) < .55] = 0
            for j in range(min(n, p)):
                x[j, j] = 3+j*.13
            query = rng.normal(size=(m, p)); query[rng.uniform(size=query.shape) < .5] = 0
            if c['data'] == 'constant':
                x[:] = 2
            elif c['data'] == 'zero':
                x[:] = 0
            elif c['data'] == 'nan':
                x[0, 0] = np.nan
            elif c['data'] == 'inf':
                x[0, 0] = np.inf
            elif c['data'] == 'query_nan':
                query[0, 0] = np.nan
            elif c['data'] == 'query_inf':
                query[0, 0] = np.inf
            raw = raw_storage(csr_matrix(x), c['scheme']); q = raw_storage(csr_matrix(query), c['scheme'])
            fit_x = raw.toarray() if c['dense'] else raw
            query_x = q.toarray() if c['query_dense'] else q
            model = TruncatedSVD(n_components=c['k'], algorithm='arpack', tol=c['tol'], random_state=c['seed'])
            source_error = None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    if c['operation']:
                        z = model.fit_transform(fit_x)
                    else:
                        model.fit(fit_x); z = model.transform(raw)
                    training = model.transform(raw); projection = model.transform(query_x)
                    inverse = model.inverse_transform(projection)
                except Exception as exc:
                    source_error = str(exc)
            lines = [' '.join(map(str, [n, p, m, c['k'], c['seed'], c['tol'], c['dense'],
                                       c['query_dense'], c['operation'], raw.nnz, q.nnz]))]
            for a in [raw, q]:
                lines.append(' '.join(map(str, a.indptr+1)))
                if a.nnz:
                    lines.extend([' '.join(map(str, a.indices+1)), ' '.join(map(str, a.data))])
            file.write_text('\n'.join(lines)+'\n')
            native = subprocess.run([str(executable), str(file)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            errors, differences, certificate = [], [], None
            if source_error is not None:
                rejected = native.returncode != 0 and 'fscikit-learn:' in native.stdout+native.stderr
                if not rejected:
                    errors.append('Source rejection lacks controlled native rejection')
                check = dict(case=number, config=c, paired_rejection=rejected, source_error=source_error)
            elif native.returncode:
                errors.append('native failure: '+(native.stdout+native.stderr)[-1500:])
                check = dict(case=number, config=c)
            else:
                rows = iter(native.stdout.splitlines()); meta = list(map(int, next(rows).split()))
                if meta != [p, model.components_.shape[0]]:
                    errors.append('fitted dimensions')
                outputs = dict(components=model.components_, singular=model.singular_values_,
                    variance=model.explained_variance_, ratio=model.explained_variance_ratio_,
                    fit_projection=z, training_projection=training, query_projection=projection, inverse=inverse)
                actual = {}
                for name, expected in outputs.items():
                    values = np.fromstring(next(rows), sep=' '); expected = np.asarray(expected).ravel(order='F')
                    actual[name] = values
                    if values.shape != expected.shape or not np.allclose(values, expected, rtol=3e-7, atol=3e-10, equal_nan=True):
                        differences.append(name)
                if list(rows):
                    errors.append('unexpected output')
                if differences == ['ratio'] and c['data'] == 'constant':
                    # This denominator is exactly zero. A different last-bit SVD
                    # variance can yield NaN versus infinity; retain both outputs.
                    valid = (np.all(np.var(x, axis=0) == 0) and
                             np.all(np.abs(actual['variance']) < 1e-25) and
                             np.all(np.abs(model.explained_variance_) < 1e-25) and
                             np.all(~np.isfinite(actual['ratio'])) and
                             np.all(~np.isfinite(model.explained_variance_ratio_)))
                    if valid:
                        certificate = dict(kind='undefined_zero_variance_ratio', native_ratio=actual['ratio'].tolist(),
                            source_ratio=model.explained_variance_ratio_.tolist(), denominator=0.)
                if differences:
                    source_failures.append(dict(case=number, fields=differences))
                    if not (allow_undefined and certificate):
                        errors.extend(differences)
                check = dict(case=number, config=c, source_differences=differences, certificate=certificate)
            check['errors'] = errors; checks.append(check)
            if errors:
                failures.append(check)
    assert frozen == {p: sha(p) for p in frozen}
    report.parent.mkdir(parents=True, exist_ok=True)
    result = dict(configurations=len(cases), checks=checks, failures=failures, source_failures=source_failures,
        numerical_certificates=sum(c.get('certificate') is not None for c in checks),
        successful=sum('paired_rejection' not in c for c in checks),
        paired_rejections=sum(c.get('paired_rejection', False) for c in checks),
        sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__, inputs_sha256=frozen)
    report.write_text(json.dumps(result, indent=2)+'\n')
    print('TruncatedSVD ARPACK:', len(cases), 'cases;', len(failures), 'failures; strict differences:', source_failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--allow-undefined-ratios', action='store_true')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report, a.allow_undefined_ratios, a.limit))
