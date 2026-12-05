"""CSC safe square against sklearn, including copy pruning and inactive data."""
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
    for x, kind in fixtures_source.fixtures():
        for copy in [False, True]:
            yield x, kind, copy
    for tail in [[7., -0.], [np.nan], [np.inf], [1.e308, 1.e-308]]:
        for cls in [csc_matrix, csc_array]:
            for copy in [False, True]:
                x = cls(([2., -3., -0.], [0, 0, 2], [0, 3, 3]), shape=(3, 2))
                x.indices = np.r_[x.indices, np.zeros(len(tail), dtype=x.indices.dtype)]
                x.data = np.r_[x.data, tail]
                yield x, 'explicit tail', copy


def run(executable, report):
    import sklearn.utils.extmath as source
    import sklearn.utils.validation as validation
    import scipy.sparse._compressed as compressed
    import scipy.sparse._data as sparse_data
    from sklearn.utils import safe_sqr
    import warnings
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs = [executable, Path(__file__).resolve(), Path(fixtures_source.__file__),
              *[Path(m.__file__) for m in [source, validation, compressed, sparse_data]]]
    frozen = {str(p): sha(p) for p in inputs}; records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-square-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, (operand, kind, copy) in enumerate(fixtures()):
            # Sparse.copy() itself prunes capacity, so preserve raw input here.
            x = type(operand)((operand.data[:operand.nnz].copy(), operand.indices[:operand.nnz].copy(),
                               operand.indptr.copy()), shape=operand.shape)
            x.data = operand.data.copy(); x.indices = operand.indices.copy()
            rows = [f'{x.shape[0]} {x.shape[1]} {len(x.data)} {int(copy)}', ' '.join(map(str, x.indptr+1))]
            if len(x.data): rows += [' '.join(map(str, x.indices+1)), ' '.join(format(v, '.17g') for v in x.data)]
            inp.write_text('\n'.join(rows)+'\n'); error = None; y = None
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try: y = safe_sqr(x, copy=copy)
                except (ValueError, TypeError) as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is None and native.returncode == 0:
                lines = out.read_text().splitlines()
                for slot, z in enumerate([x, y]):
                    rows = lines[slot*4:slot*4+4]
                    if list(map(int, rows[0].split())) != [len(z.data), int(z.nnz)]: differences.append(f'metadata {slot}')
                    if not np.array_equal(np.fromstring(rows[1], sep=' ', dtype=int), z.indptr+1): differences.append(f'pointers {slot}')
                    if not np.array_equal(np.fromstring(rows[2], sep=' ', dtype=int), z.indices+1): differences.append(f'indices {slot}')
                    data = np.fromstring(rows[3], sep=' ')
                    if not np.array_equal(data, z.data, equal_nan=True): differences.append(f'data {slot}')
                    elif not np.array_equal(np.signbit(data[z.data == 0]), np.signbit(z.data[z.data == 0])): differences.append(f'zero signs {slot}')
            records.append(dict(case=number, kind=kind, shape=x.shape, copy=copy, source_error=error,
                                differences=differences, stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC square:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
