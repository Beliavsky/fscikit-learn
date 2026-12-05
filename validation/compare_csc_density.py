"""CSC stored density against sklearn, including products beyond 2**53."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csc_array, csc_matrix
import sklearn
from sklearn.utils.extmath import density
import compare_csc_norms as fixtures_source


def fixtures():
    for x, kind in fixtures_source.fixtures(): yield x, kind, 0
    for number, (n, p, active) in enumerate([(2147483647, 4194305, 1), (2147483646, 4194307, 3), (2000000001, 5000003, 7)]):
        ptr = np.full(p+1, active, dtype=np.int32); ptr[0] = 0
        cls = csc_array if number % 2 else csc_matrix
        x = cls((np.zeros(active), np.zeros(active, dtype=np.int32), ptr), shape=(n, p))
        x.indices = np.r_[x.indices, np.zeros(2, dtype=x.indices.dtype)]
        x.data = np.r_[x.data, [0., 0.]]
        yield x, 'wide shape product', 1


def run(executable, report):
    import sklearn.utils.extmath as source
    import scipy.sparse._compressed as compressed
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = [executable, Path(__file__).resolve(), Path(fixtures_source.__file__), Path(source.__file__), Path(compressed.__file__)]
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-density-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (x, kind, mode) in enumerate(fixtures()):
            rows = [f'{x.shape[0]} {x.shape[1]} {len(x.data)} {mode} {x.nnz}']
            if not mode:
                rows += [' '.join(map(str, x.indptr+1))]
                if len(x.data): rows += [' '.join(map(str, x.indices+1)), ' '.join(format(v, '.17g') for v in x.data)]
            inp.write_text('\n'.join(rows)+'\n'); expected = None; error = None
            try: expected = density(x)
            except ZeroDivisionError as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []; actual = None
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is None and native.returncode == 0:
                rows = out.read_text().splitlines(); actual = float(rows[0])
                if actual != expected: differences.append('density')
                if list(map(int, rows[1].split())) != [len(x.data), int(x.nnz)]: differences.append('metadata')
                if not mode:
                    if not np.array_equal(np.fromstring(rows[2], sep=' ', dtype=int), x.indptr+1): differences.append('pointers')
                    if not np.array_equal(np.fromstring(rows[3], sep=' ', dtype=int), x.indices+1): differences.append('indices')
                    data = np.fromstring(rows[4], sep=' ')
                    if not np.array_equal(data, x.data, equal_nan=True): differences.append('data')
                    elif not np.array_equal(np.signbit(data[x.data == 0]), np.signbit(x.data[x.data == 0])): differences.append('zero signs')
                elif rows[2].strip() != 'T': differences.append('large raw storage changed')
            if error is not None and native.returncode and 'density denominator is zero' not in native.stdout+native.stderr:
                differences.append('zero-denominator diagnostic')
            records.append(dict(case=number, kind=kind, shape=x.shape, capacity=len(x.data), nnz=int(x.nnz),
                                differences=differences, expected=expected, actual=actual, source_error=error,
                                stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC density:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
