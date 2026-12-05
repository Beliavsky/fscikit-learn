"""CSC batch/online moments, raw storage and old-state mutation against sklearn."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.utils.sparsefuncs import mean_variance_axis, incr_mean_variance_axis
import compare_sparse_moments as base

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for number, original in enumerate(base.fixtures()):
        c = original.copy(); a = original['x']
        cls = sp.csc_array if number % 2 else sp.csc_matrix
        x = cls((a.data.copy(), a.indices.copy(), a.indptr.copy()), shape=a.shape[::-1])
        if number % 3 == 0 and x.shape[0]:
            x.indices = np.r_[x.indices, np.zeros(7, dtype=x.indices.dtype)]
            x.data = np.r_[x.data, [np.nan, np.inf, -np.inf, -0., 0., 1.e308, 99.]]
        c.update(x=x, axis=1-c['axis'] if c['axis'] in (0, 1) else c['axis'])
        yield c


def encode(c):
    rows = base.encode(c)
    header = rows[0].split(); header[4] = str(len(c['x'].data)); rows[0] = ' '.join(header)
    return rows


def run(executable, report):
    import sklearn.utils.sparsefuncs as sparsefuncs
    inputs = [executable, Path(__file__).resolve(), Path(base.__file__).resolve(), Path(sparsefuncs.__file__),
              Path(sklearn.__file__).parent/'utils/sparsefuncs_fast.pyx',
              Path(sklearn.__file__).parent/'utils/sparsefuncs_fast.cp313-win_amd64.pyd']
    frozen = {str(p): sha(p) for p in inputs}; accepted = []; rejected = []; records = []
    for number, c in enumerate(fixtures()):
        x = c['x']; lm = c.get('lm', np.empty(0)).copy(); lv = c.get('lv', np.empty(0)).copy()
        data = x.data.copy(); idx = x.indices.copy(); ptr = x.indptr.copy()
        kw = dict(axis=c['axis'], weights=c['w']); error = None
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            try:
                if c['mode']:
                    wanted = incr_mean_variance_axis(x, last_mean=lm, last_var=lv, last_n=np.copy(c['ln']), **kw)
                else: wanted = mean_variance_axis(x, return_sum_weights=True, **kw)
            except (ValueError, TypeError, OverflowError) as problem: error = str(problem)
        base.exact(data, x.data); assert np.array_equal(idx, x.indices) and np.array_equal(ptr, x.indptr)
        item = (number, c, error)
        if error is not None: rejected.append(item)
        else: accepted.append((number, c, wanted, lm, lv))
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-moments-inputs-') as directory:
        directory = Path(directory); inp = directory/'accepted.txt'; out = directory/'accepted_out.txt'
        lines = [str(len(accepted))]
        for _, c, *_ in accepted: lines += encode(c)
        inp.write_text('\n'.join(lines)+'\n')
        native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True)
        assert native.returncode == 0, (native.stdout, native.stderr)
        words = iter(out.read_text().split()); compared = 0; mutations = 0; categories = {}
        def ints(n): return np.array([int(next(words)) for _ in range(n)], dtype=np.int64)
        def array(): return ints(int(next(words))).view(np.float64)
        for sequence, (number, c, wanted, lm, lv) in enumerate(accepted):
            assert next(words) == 'case' and int(next(words)) == sequence+1
            for field, expected in zip(['mean', 'variance', 'sum_weights'], wanted):
                actual = array()
                try: base.exact(actual, expected)
                except AssertionError as e: raise AssertionError((number, field, c, actual, expected)) from e
                compared += actual.size
            if c['mode']:
                base.exact(array(), lm); base.exact(array(), lv); compared += lm.size+lv.size
                mutations += not (np.array_equal(lm, c['lm'], equal_nan=True) and np.array_equal(lv, c['lv'], equal_nan=True))
            x = c['x']; ptr = ints(x.shape[1]+1)-1; idx = ints(len(x.data))-1; data = array()
            assert np.array_equal(ptr, x.indptr) and np.array_equal(idx, x.indices)
            base.exact(data, x.data); compared += ptr.size+idx.size+data.size
            key = ('incremental' if c['mode'] else 'batch')+'_axis'+str(c['axis'])
            categories[key] = categories.get(key, 0)+1
            records.append(dict(case=number, mode=c['mode'], axis=c['axis'], shape=x.shape,
                                capacity=len(x.data), nnz=int(x.nnz), passed=True))
        assert next(words, None) is None
        def guard(item):
            number, c, error = item; inp = directory/f'guard{number}.txt'; out = directory/f'out{number}.txt'
            inp.write_text('\n'.join(['1']+encode(c))+'\n')
            p = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            assert p.returncode != 0 and 'SIGFPE' not in p.stderr, (number, error, p.stdout, p.stderr)
            return dict(case=number, source_error=error, passed=True, stdout=p.stdout, stderr=p.stderr)
        with ThreadPoolExecutor(max_workers=4) as pool: guards = list(pool.map(guard, rejected))
        native_guards = []
        for name, message in [('short_batch_weights', 'weight buffer'), ('invalid_csc', 'index is out of bounds')]:
            p = subprocess.run([str(executable), name], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            assert p.returncode != 0 and message in p.stdout+p.stderr
            native_guards.append(dict(case=name, passed=True))
    assert frozen == {p: sha(p) for p in frozen}
    result = dict(configurations=len(accepted)+len(rejected), accepted=len(accepted), paired_rejections=len(rejected),
                  failures=[], all_values_and_zero_signs_exact=True, compared_values=compared,
                  mutated_statistics_cases=mutations, categories=categories, records=records, guards=guards,
                  native_guards=native_guards, inputs_sha256=frozen,
                  versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__))
    report.parent.mkdir(parents=True, exist_ok=True); report.write_text(json.dumps(result, indent=2)+'\n')
    print('CSC moments:', len(accepted), 'exact accepted cases;', len(rejected), 'paired rejections;', compared, 'values', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args(); run(a.executable.resolve(), a.report)
