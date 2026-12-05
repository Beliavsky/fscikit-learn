"""Exact CSC extrema and input-mutation comparisons against sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csc_array, csc_matrix
import sklearn
from sklearn.utils.sparsefuncs import min_max_axis


def fixtures():
    for number, (shape, mode, axis, ignore) in enumerate(itertools.product(
            [(0, 0), (0, 3), (3, 0), (1, 1), (3, 5), (8, 4), (51, 3)],
            range(4), [-2, -1, 0, 1], [False, True])):
        yield dict(shape=shape, mode=mode, axis=axis, ignore=ignore, array=bool(number % 2), seed=number)
    for axis in [-3, 2, 3]:
        yield dict(shape=(3, 5), mode=0, axis=axis, ignore=False, array=False, seed=0)


def matrix(c):
    n, p = c['shape']; rng = np.random.RandomState(c['seed'])
    ptr = [0]; idx = []; data = []
    for j in range(p):
        count = int(rng.randint(3*n+1)) if n else 0
        rows = rng.randint(n, size=count) if n else np.array([], dtype=int)
        if c['mode'] in (0, 1): rows = np.unique(rows)
        idx.extend(rows.tolist())
        data.extend(rng.choice([-0., 0., 1., -3., np.nan, np.inf, -np.inf,
                                1.e308, -1.e308, 1.e16, -1.e16, 1.e-300], len(rows)).tolist())
        ptr.append(len(data))
    cls = csc_array if c['array'] else csc_matrix
    x = cls((np.array(data, dtype=float), np.array(idx, dtype=int), np.array(ptr)), shape=(n, p))
    if c['mode'] in (1, 3) and n:
        x.indices = np.r_[x.indices, np.zeros(7, dtype=x.indices.dtype)]
        x.data = np.r_[x.data, [np.nan, -0., 99., -1., np.inf, -np.inf, 1.]]
    return x


def run(executable, report):
    import sklearn.utils.sparsefuncs as sparsefuncs
    import sklearn.utils.fixes as fixes
    import scipy.sparse._data as sparse_data
    import scipy.sparse._compressed as compressed
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__).resolve(),
              *map(lambda m: Path(m.__file__), [sparsefuncs, fixes, sparse_data, compressed])]}
    records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-extrema-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, c in enumerate(fixtures()):
            x = matrix(c)
            rows = [f'{x.shape[0]} {x.shape[1]} {len(x.data)} {c["axis"]} {int(c["ignore"])}',
                    ' '.join(map(str, x.indptr+1))]
            if len(x.data): rows += [' '.join(map(str, x.indices+1)), ' '.join(format(v, '.17g') for v in x.data)]
            inp.write_text('\n'.join(rows)+'\n'); error = None; expected = None
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try: expected = min_max_axis(x, c['axis'], ignore_nan=c['ignore'])
                except (ValueError, TypeError) as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True)
            differences = []; actual = None
            if bool(native.returncode) != bool(error): differences.append('rejection')
            if error is None and native.returncode == 0:
                lines = out.read_text().splitlines()
                metadata = list(map(int, lines[0].split()))
                actual = [np.fromstring(lines[i], sep=' ') for i in (1, 2)]
                ni = np.fromstring(lines[3], sep=' ', dtype=int)
                nj = np.fromstring(lines[4], sep=' ', dtype=int)
                nd = np.fromstring(lines[5], sep=' ')
                if metadata != [len(expected[0]), len(x.data), int(x.nnz)]: differences.append('metadata')
                if not np.array_equal(ni, x.indptr+1) or not np.array_equal(nj, x.indices+1): differences.append('structure')
                for name, a, e in [('min', actual[0], expected[0]), ('max', actual[1], expected[1]), ('data', nd, x.data)]:
                    if not np.array_equal(a, e, equal_nan=True): differences.append(name)
                    elif not np.array_equal(np.signbit(a[e == 0]), np.signbit(e[e == 0])): differences.append(name+' zero signs')
            records.append(dict(case=number, config=c, differences=differences, source_error=error,
                                stdout=native.stdout, stderr=native.stderr,
                                expected=None if expected is None else [v.tolist() for v in expected],
                                actual=None if actual is None else [v.tolist() for v in actual]))
    assert frozen == {p: sha(p) for p in frozen}, 'reference inputs changed'
    failures = [v['case'] for v in records if v['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(v['source_error'] is not None and not v['differences'] for v in records),
        versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__),
        inputs_sha256=frozen, records=records), indent=2)+'\n')
    print('CSC extrema:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
