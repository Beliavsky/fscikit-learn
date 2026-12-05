"""CSC/dense/tensor and mixed compressed products against pinned sklearn/SciPy."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.utils.extmath import safe_sparse_dot


def sparse(shape, fmt, kind, seed):
    n, p = shape; outer, inner = shape if fmt == 'csr' else shape[::-1]
    rng = np.random.RandomState(seed); ptr = [0]; idx = []; data = []
    for j in range(outer):
        count = int(rng.randint(2*inner+1)) if inner else 0
        keys = rng.randint(inner, size=count) if inner else np.array([], dtype=int)
        if kind == 'finite': keys = np.unique(keys)
        idx.extend(keys.tolist())
        pool = [0., -0., 1., -3., 2., .5]
        if kind == 'ieee': pool += [np.nan, np.inf, -np.inf]
        if kind == 'cancel': pool = [1.e16, -1.e16, 1., -1., 0.]
        data.extend(rng.choice(pool, len(keys)).tolist()); ptr.append(len(data))
    cls = getattr(sp, fmt+('_array' if seed % 2 else '_matrix'))
    x = cls((np.array(data), np.array(idx, dtype=int), np.array(ptr)), shape=shape)
    if fmt == 'csc' and inner and kind != 'finite':
        x.indices = np.r_[x.indices, np.zeros(3, dtype=x.indices.dtype)]
        x.data = np.r_[x.data, [np.nan, -0., 1.e308]]
    return x


def fixtures():
    for n, kind in itertools.product([0, 1, 7, 31], ['finite', 'raw', 'ieee', 'cancel']):
        a = sparse((4, n), 'csc', kind, n+71); b = sparse((n, 5), 'csc', kind, n+93)
        rng = np.random.RandomState(51+n)
        for rank in [1, 2, 3]:
            right = rng.choice([-2., 0., 1., 3.], size=(n,) if rank == 1 else (n, 5) if rank == 2 else (2, n, 3))
            left = rng.choice([-2., 0., 1., 3.], size=(n,) if rank == 1 else (4, n) if rank == 2 else (2, 3, n))
            yield a, right, True, kind
            yield left, b, True, kind
        for af, bf in [('csc', 'csc'), ('csc', 'csr'), ('csr', 'csc')]:
            x = a if af == 'csc' else sparse((4, n), af, kind, n+117)
            y = b if bf == 'csc' else sparse((n, 5), bf, kind, n+151)
            for dense in [False, True]: yield x, y, dense, kind
    for m, p in [(0, 5), (4, 0), (0, 0)]:
        a = sparse((m, 3), 'csc', 'raw', 191); b = sparse((3, p), 'csc', 'raw', 213)
        for dense in [False, True]: yield a, b, dense, 'empty outer'
        yield a, np.ones((3, p)), True, 'empty outer'
        yield np.ones((m, 3)), b, True, 'empty outer'
    for left in [True, False]:
        x = sparse((2, 3), 'csc', 'raw', 7)
        yield (x if left else np.ones((2, 4))), (np.ones((4, 2)) if left else x), True, 'bad contraction'


def run(executable, report):
    import sklearn.utils.extmath as source
    import scipy.sparse._compressed as compressed
    import scipy.sparse._base as base
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    inputs = [executable, Path(__file__).resolve(), Path(source.__file__), Path(compressed.__file__), Path(base.__file__), root/'validation/csc_dot_sources.json']
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-dot-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (a, b, dense, kind) in enumerate(fixtures()):
            flags = [0 if not sp.issparse(x) else 1 if x.format == 'csr' else 2 for x in (a, b)]
            dims = lambda x: list(x.shape)+[1]*(3-x.ndim)
            rows = [' '.join(map(str, [a.ndim, b.ndim, *flags, int(not dense)])), ' '.join(map(str, dims(a))), ' '.join(map(str, dims(b)))]
            before = []
            for x in (a, b):
                if sp.issparse(x):
                    rows += [str(len(x.data)), ' '.join(map(str, x.indptr+1)), ' '.join(map(str, x.indices+1)), ' '.join(format(v, '.17g') for v in x.data)]
                    before.append((x.indptr.copy(), x.indices.copy(), x.data.copy()))
                else:
                    rows += [' '.join(format(v, '.17g') for v in x.ravel(order='F'))]; before.append(None)
            inp.write_text('\n'.join(rows)+'\n'); expected = None; error = None
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try: expected = safe_sparse_dot(a, b, dense_output=dense)
                except (ValueError, IndexError) as problem: error = str(problem)
            for x, saved in zip((a, b), before):
                if saved is not None:
                    assert np.array_equal(x.indptr, saved[0]) and np.array_equal(x.indices, saved[1])
                    assert np.array_equal(x.data.view(np.int64), saved[2].view(np.int64)), 'Source input mutated'
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is None and native.returncode == 0:
                lines = iter(out.read_text().splitlines())
                def values(wanted, label):
                    actual = np.fromstring(next(lines), sep=' ')
                    if not np.array_equal(actual, wanted, equal_nan=True): differences.append(label)
                    elif not np.array_equal(np.signbit(actual[wanted == 0]), np.signbit(wanted[wanted == 0])): differences.append(label+' zero signs')
                def compressed_result(z, label):
                    header = next(lines).split()
                    if header != [label, z.format.upper(), str(z.shape[0]), str(z.shape[1]), str(len(z.data)), str(z.nnz)]: differences.append(label+' format/shape/count')
                    if not np.array_equal(np.fromstring(next(lines), sep=' ', dtype=int), z.indptr): differences.append(label+' pointers')
                    if not np.array_equal(np.fromstring(next(lines), sep=' ', dtype=int), z.indices): differences.append(label+' indices')
                    values(z.data, label+' data')
                if sp.issparse(expected): compressed_result(expected, 'R')
                else:
                    header = next(lines).split()
                    if header != ['D', str(expected.ndim), *map(str, expected.shape)]: differences.append('dense shape')
                    values(expected.ravel(order='F'), 'dense values')
                for label, x in zip(['A', 'B'], (a, b)):
                    if sp.issparse(x): compressed_result(x, label)
                assert next(lines, None) is None
            records.append(dict(case=number, kind=kind, formats=flags, shapes=[a.shape, b.shape], dense_output=dense,
                                differences=differences, source_error=error, stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC dot:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
