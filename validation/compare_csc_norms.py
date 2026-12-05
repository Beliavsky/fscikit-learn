"""CSC row norms versus sklearn, including raw duplicates and accumulation order."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csc_array, csc_matrix
import sklearn
from sklearn.utils.extmath import row_norms


def fixtures():
    for number, (shape, mode, array, special) in enumerate(itertools.product(
            [(0, 0), (0, 3), (3, 0), (1, 1), (3, 5), (17, 31), (129, 7)],
            range(4), [False, True], [False, True])):
        n, p = shape; rng = np.random.RandomState(731+number); ptr = [0]; idx = []; data = []
        pool = [-0., 0., 3., -4., 12., 1.e16, 1.e-150]
        if special: pool += [np.nan, np.inf, -np.inf, 1.e308, np.nextafter(0., 1.)]
        for j in range(p):
            count = int(rng.randint(2*n+1)) if n else 0
            rows = rng.randint(n, size=count) if n else np.array([], dtype=int)
            if mode < 2: rows = np.unique(rows)
            idx.extend(rows.tolist()); data.extend(rng.choice(pool, len(rows)).tolist()); ptr.append(len(data))
        cls = csc_array if array else csc_matrix
        x = cls((np.array(data), np.array(idx, dtype=int), np.array(ptr)), shape=shape)
        if mode in (1, 3) and n:
            x.indices = np.r_[x.indices, np.zeros(7, dtype=x.indices.dtype)]
            x.data = np.r_[x.data, [np.nan, np.inf, -np.inf, -0., 1.e308, 99., 0.]]
        yield x, f'raw mode {mode}, special {special}'
    for length in [7, 8, 127, 128, 129, 257, 8193]:
        values = np.resize([1.e8, 1., -1., 3., -4., 1.e-150], length)
        yield csc_matrix((values, np.zeros(length, dtype=int), np.arange(length+1)), shape=(1, length)), 'long row'


def run(executable, report):
    import sklearn.utils.extmath as extmath
    import sklearn.utils.sparsefuncs_fast as fast
    import scipy.sparse._csc as csc_source
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = [executable, Path(__file__).resolve(), *[Path(m.__file__) for m in [extmath, fast, csc_source]],
              Path(sklearn.__file__).parent/'utils/sparsefuncs_fast.pyx']
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-norms-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (x, kind) in enumerate(fixtures()):
            ptr = x.indptr.copy(); idx = x.indices.copy(); data = x.data.copy()
            rows = [f'{x.shape[0]} {x.shape[1]} {len(data)}', ' '.join(map(str, ptr+1))]
            if len(data): rows += [' '.join(map(str, idx+1)), ' '.join(format(v, '.17g') for v in data)]
            inp.write_text('\n'.join(rows)+'\n')
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always'); expected = [row_norms(x), row_norms(x, squared=True)]
            assert np.array_equal(ptr, x.indptr) and np.array_equal(idx, x.indices)
            assert np.array_equal(data.view(np.int64), x.data.view(np.int64)), 'Source input mutated'
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []; actual = None
            if native.returncode: differences.append('native rejection')
            else:
                rows = out.read_text().splitlines(); actual = [np.fromstring(rows[i], sep=' ') for i in (1, 2)]
                if list(map(int, rows[0].split())) != [x.shape[0], len(data), int(x.nnz)]: differences.append('metadata')
                if not np.array_equal(np.fromstring(rows[3], sep=' ', dtype=int), ptr+1): differences.append('pointers')
                if not np.array_equal(np.fromstring(rows[4], sep=' ', dtype=int), idx+1): differences.append('indices')
                nd = np.fromstring(rows[5], sep=' ')
                for name, a, e in [('norms', actual[0], expected[0]), ('squares', actual[1], expected[1]), ('data', nd, data)]:
                    if not np.array_equal(a, e, equal_nan=True): differences.append(name)
                    elif not np.array_equal(np.signbit(a[e == 0]), np.signbit(e[e == 0])): differences.append(name+' zero signs')
            records.append(dict(case=number, kind=kind, shape=x.shape, capacity=len(data), nnz=int(x.nnz),
                                differences=differences, expected=[a.tolist() for a in expected],
                                actual=None if actual is None else [a.tolist() for a in actual], stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures, paired_rejections=0, records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC norms:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
