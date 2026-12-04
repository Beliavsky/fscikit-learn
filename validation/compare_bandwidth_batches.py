"""Source bandwidth comparison across automatic search and 500-row boundaries."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy, sklearn
from sklearn.cluster import estimate_bandwidth


def cases():
    for seed, n, p, q, ns in itertools.product([7, 42], [1, 19, 499, 500, 501, 1001],
                                              [1, 3, 17], [0., .3, .5, 1.], [None, 17]):
        yield dict(seed=seed, n=n, p=p, quantile=q, n_samples=ns, pattern='random')
    for n, p, q, pattern in itertools.product([7, 501], [1, 17], [0., .3, 1.],
            ['duplicate', 'zero', 'negative_zero', 'translated', 'tiny', 'large']):
        yield dict(seed=42, n=n, p=p, quantile=q, n_samples=None, pattern=pattern)
    for change in [dict(n=0), dict(p=0), dict(quantile=-.1), dict(quantile=1.1),
                   dict(quantile=float('nan')), dict(quantile=float('inf')), dict(seed=-1),
                   dict(n_samples=-1), dict(pattern='nan'), dict(pattern='inf')]:
        yield dict(dict(seed=42, n=7, p=3, quantile=.3, n_samples=None, pattern='random'), **change)


def fixture(c):
    x = np.random.RandomState(max(c['seed'], 0)).normal(size=(c['n'], c['p']))
    pattern = c['pattern']
    if pattern == 'duplicate': x[1::2] = x[0]
    if pattern == 'zero': x[:] = 0.
    if pattern == 'negative_zero': x[:] = -0.
    if pattern == 'translated': x += 1.e6
    if pattern == 'tiny': x *= 1.e-160
    if pattern == 'large': x *= 1.e150
    if pattern == 'nan': x[0, 0] = np.nan
    if pattern == 'inf': x[0, 0] = np.inf
    header = f"{len(x)} {c['p']} {c['n_samples'] or 0} {c['seed']} {c['quantile']:.17g}\n"
    data = header+'\n'.join(' '.join(f'{v:.17g}' for v in row) for row in x)+'\n'
    return data, x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--stop', type=int); a = ap.parse_args()
    a.report.parent.mkdir(parents=True, exist_ok=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest = sha(a.executable); configs = list(cases())
    if a.workers > 1:
        width = (len(configs)+a.workers-1)//a.workers
        def part(start):
            report = a.report.with_name(a.report.stem+f'_part{start}.json')
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--executable', str(a.executable.resolve()),
                '--report', str(report), '--start', str(start), '--stop', str(min(start+width, len(configs)))], stdin=subprocess.DEVNULL)
            r = json.loads(report.read_text()); assert p.returncode == bool(r['failures']); return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts = list(pool.map(part, range(0, len(configs), width)))
        records = sorted((r for p in parts for r in p['records']), key=lambda r:r['index'])
        assert [r['index'] for r in records] == list(range(len(configs)))
        assert all(p['source_sha256'] == parts[0]['source_sha256'] and p['executable_sha256'] == digest for p in parts)
        result = dict(parts[0], records=records, configurations=len(records),
            accepted=sum(p['accepted'] for p in parts), paired_rejections=sum(p['paired_rejections'] for p in parts),
            failures=[r['index'] for r in records if r['differences']])
    else:
        records = []
        for index, c in enumerate(configs[a.start:a.stop], a.start):
            data, x = fixture(c); inp=a.report.with_suffix('.in'); out=a.report.with_suffix('.out'); inp.write_text(data)
            expected = actual = error = None; differences = []
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    expected = float(estimate_bandwidth(x, quantile=c['quantile'], n_samples=c['n_samples'], random_state=c['seed']))
            except Exception as exc: error = f'{type(exc).__name__}: {exc}'
            p = subprocess.run([str(a.executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if p.returncode == 0 and error is None:
                actual = float(out.read_text())
                if not np.isclose(actual, expected, rtol=3e-12, atol=3e-12, equal_nan=True): differences.append('bandwidth')
                elif actual == expected == 0 and np.signbit(actual) != np.signbit(expected): differences.append('zero_sign')
            elif (p.returncode == 0) != (error is None): differences.append('acceptance')
            if p.returncode not in [0,1] or p.returncode == 1 and 'fscikit-learn:' not in p.stdout: differences.append('abnormal_exit')
            records.append(dict(index=index, config=c, input_sha256=hashlib.sha256(data.encode()).hexdigest(),
                expected=expected, actual=actual, source_error=error, returncode=p.returncode,
                stdout=p.stdout, stderr=p.stderr, differences=differences))
            if index % 200 == 0: print(index, '/', len(configs), 'bandwidth fixtures', flush=True)
        sk=Path(sklearn.__file__).parent; sc=Path(scipy.__file__).parent; nr=Path(np.__file__).parent
        files=[sk/'cluster/_mean_shift.py', sk/'neighbors/_base.py', sk/'utils/validation.py',
            *sk.glob('neighbors/_kd_tree*.pyd'), *sk.glob('metrics/_pairwise_distances_reduction/*.pyd'),
            *sc.glob('linalg/_fblas*.pyd'), *nr.glob('_core/_multiarray_umath*.pyd')]
        result=dict(configurations=len(records), records=records,
            failures=[r['index'] for r in records if r['differences']], accepted=sum(r['source_error'] is None for r in records),
            paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
            numerical_certificates=0, sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
            executable=str(a.executable.resolve()), executable_sha256=digest, source_sha256={str(p):sha(p) for p in files})
    assert sha(a.executable) == digest
    a.report.write_text(json.dumps(result, indent=2)+'\n')
    print('Batched bandwidth:', len(result['records']), result['failures'], flush=True)
    raise SystemExit(bool(result['failures']))


if __name__ == '__main__': main()
