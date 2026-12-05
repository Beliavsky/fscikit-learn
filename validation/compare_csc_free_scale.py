"""CSC preprocessing.scale copy and in-place contracts against sklearn."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csc_array, csc_matrix
import sklearn
import compare_csc_square as fixtures_source


def fixtures():
    for x, kind, copy in fixtures_source.fixtures():
        for standard in [False, True]: yield x, kind, copy, 0, False, standard
    for value in [np.nextafter(2*np.sqrt(10*np.finfo(float).eps), 0.), 2*np.sqrt(10*np.finfo(float).eps),
                  np.nextafter(2*np.sqrt(10*np.finfo(float).eps), np.inf)]:
        for copy in [False, True]:
            yield csc_matrix(([value], [0], [0, 1]), shape=(2, 1)), 'variance boundary', copy, 0, False, True
    for capacity in [4, 5, 6, 7]:
        for copy in [False, True]:
            x = csc_matrix(([2., 4.], [0, 1], [0, 2]), shape=(4, 1))
            x.indices = np.resize([0, 1], capacity).astype(x.indices.dtype)
            x.data = np.r_[x.data, np.full(capacity-2, 99.)]
            yield x, 'transpose pruning boundary', copy, 0, False, True
    for axis, center, copy in [(1, False, True), (-1, False, False), (2, False, True), (0, True, True), (0, True, False)]:
        yield csc_matrix([[1., 0.], [0., 2.]]), 'invalid sparse parameters', copy, axis, center, True


def run(executable, report):
    import sklearn.preprocessing._data as source
    import sklearn.utils.sparsefuncs as sparsefuncs
    import sklearn.utils.validation as validation
    import scipy.sparse._compressed as compressed
    import scipy.sparse._data as sparse_data
    import compare_csc_norms as norm_fixtures
    from sklearn.preprocessing import scale
    import warnings
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = [executable, Path(__file__).resolve(), Path(fixtures_source.__file__), Path(norm_fixtures.__file__),
              *[Path(m.__file__) for m in [source, sparsefuncs, validation, compressed, sparse_data]]]
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-free-scale-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (operand, kind, copy, axis, center, standard) in enumerate(fixtures()):
            # Sparse.copy() itself prunes capacity, so preserve raw input here.
            x = type(operand)((operand.data[:operand.nnz].copy(), operand.indices[:operand.nnz].copy(),
                               operand.indptr.copy()), shape=operand.shape)
            x.data = operand.data.copy(); x.indices = operand.indices.copy()
            rows = [f'{x.shape[0]} {x.shape[1]} {len(x.data)} {int(copy)} {axis} {int(center)} {int(standard)}', ' '.join(map(str, x.indptr+1))]
            if len(x.data): rows += [' '.join(map(str, x.indices+1)), ' '.join(format(v, '.17g') for v in x.data)]
            inp.write_text('\n'.join(rows)+'\n'); error = None; y = None
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try: y = scale(x, axis=axis, with_mean=center, with_std=standard, copy=copy)
                except (ValueError, TypeError) as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is None and native.returncode == 0:
                lines = out.read_text().splitlines(); flags = lines.pop(0).split()
                if flags != ['F', 'F']: differences.append('correction flags')
                for slot, z in enumerate([x, y]):
                    rows = lines[slot*4:slot*4+4]
                    if list(map(int, rows[0].split())) != [len(z.data), int(z.nnz)]: differences.append(f'metadata {slot}')
                    if not np.array_equal(np.fromstring(rows[1], sep=' ', dtype=int), z.indptr+1): differences.append(f'pointers {slot}')
                    if not np.array_equal(np.fromstring(rows[2], sep=' ', dtype=int), z.indices+1): differences.append(f'indices {slot}')
                    data = np.fromstring(rows[3], sep=' ')
                    if not np.array_equal(data, z.data, equal_nan=True): differences.append(f'data {slot}')
                    elif not np.array_equal(np.signbit(data[z.data == 0]), np.signbit(z.data[z.data == 0])): differences.append(f'zero signs {slot}')
            records.append(dict(case=number, kind=kind, shape=x.shape, copy=copy, axis=axis, center=center, standard=standard, source_error=error,
                                differences=differences, stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC free scale:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
