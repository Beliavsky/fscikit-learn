"""CSC BFS exact lengths and input storage versus pinned sklearn graph helper."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csc_array, csc_matrix
import sklearn
from sklearn.utils.graph import single_source_shortest_path_length


def fixtures():
    for number, (shape, mode, cutoff) in enumerate(itertools.product(
            [(1, 1), (2, 2), (7, 7), (31, 31), (3, 0), (3, 2), (3, 7), (5, 2)],
            range(4), [None, 0, 1, 3])):
        n, p = shape; rng = np.random.RandomState(517+n*17+p*3+mode)
        ptr = [0]; idx = []; data = []
        for j in range(p):
            count = int(rng.randint(2*n+1))
            rows = rng.randint(n, size=count)
            if mode < 2: rows = np.unique(rows)
            idx.extend(rows.tolist())
            data.extend(rng.choice([0., -0., 1., -1., np.nan, np.inf, -np.inf], len(rows)).tolist())
            ptr.append(len(data))
        cls = csc_array if number % 2 else csc_matrix
        x = cls((np.array(data), np.array(idx, dtype=int), np.array(ptr)), shape=shape)
        if mode in (1, 3):
            x.indices = np.r_[x.indices, np.resize(np.arange(n), 7).astype(x.indices.dtype)]
            x.data = np.r_[x.data, [np.nan, -0., np.inf, -np.inf, 1., -1., 0.]]
        yield x, n//2, cutoff, f'random raw mode {mode}'
    for shape, start, cutoff in [( (0, 0), 0, None), ((0, 3), 0, None),
                                ((4, 4), -1, None), ((4, 4), 4, None), ((4, 4), 0, -2)]:
        yield csc_matrix(shape), start, cutoff, 'invalid'
    for cutoff in [None, 0, 1, 2, 7]:
        # A numeric-zero directed chain formed entirely from raw +1/-1 pairs.
        x = csc_matrix((np.tile([1., -1.], 6), np.repeat(np.arange(6), 2),
                        np.r_[0, np.arange(0, 13, 2)]), shape=(7, 7))
        yield x, 0, cutoff, 'cancelled chain'
        x = csc_array((np.zeros(6), np.arange(6), np.r_[0, np.arange(7)]), shape=(7, 7))
        yield x, 0, cutoff, 'explicit zero chain'


def run(executable, report):
    import sklearn.utils.graph as graph_source
    import scipy.sparse._csc as csc_source
    import scipy.sparse._csr as csr_source
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = [executable, Path(__file__).resolve(), *[Path(m.__file__) for m in [graph_source, csc_source, csr_source]]]
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-graph-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (x, start, cutoff, kind) in enumerate(fixtures()):
            ptr = x.indptr.copy(); idx = x.indices.copy(); data = x.data.copy()
            rows = [f'{x.shape[0]} {x.shape[1]} {len(data)} {start+1} {-1 if cutoff is None else cutoff}',
                    ' '.join(map(str, ptr+1))]
            if len(data): rows += [' '.join(map(str, idx+1)), ' '.join(format(v, '.17g') for v in data)]
            inp.write_text('\n'.join(rows)+'\n'); expected = None; error = None
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try:
                    paths = single_source_shortest_path_length(x, start, cutoff=cutoff)
                    expected = np.full(x.shape[0], -1, dtype=int)
                    for node, length in paths.items(): expected[node] = length
                except (ValueError, IndexError) as problem: error = str(problem)
            assert np.array_equal(ptr, x.indptr) and np.array_equal(idx, x.indices)
            assert np.array_equal(data.view(np.int64), x.data.view(np.int64)), 'Source CSC input mutated'
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []; actual = None
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is None and native.returncode == 0:
                rows = out.read_text().splitlines(); actual = np.fromstring(rows[1], sep=' ', dtype=int)
                if int(rows[0]) != len(expected) or not np.array_equal(actual, expected): differences.append('lengths')
                if list(map(int, rows[2].split())) != [len(data), int(x.nnz)]: differences.append('storage metadata')
                if not np.array_equal(np.fromstring(rows[3], sep=' ', dtype=int), ptr+1): differences.append('pointers')
                if not np.array_equal(np.fromstring(rows[4], sep=' ', dtype=int), idx+1): differences.append('indices')
                values = np.fromstring(rows[5], sep=' ')
                if not np.array_equal(values, data, equal_nan=True): differences.append('data')
                elif not np.array_equal(np.signbit(values[data == 0]), np.signbit(data[data == 0])): differences.append('zero signs')
            records.append(dict(case=number, kind=kind, shape=x.shape, source=start, cutoff=cutoff,
                                capacity=len(data), nnz=int(x.nnz), source_error=error, differences=differences,
                                expected=None if expected is None else expected.tolist(),
                                actual=None if actual is None else actual.tolist(), stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC graph:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
