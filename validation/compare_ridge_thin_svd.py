"""Public Ridge SVD factors, cutoff boundaries and wide inputs versus sklearn 1.6.1."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import ridge_regression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    root = Path(__file__).resolve().parents[1]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest = json.loads((root/'validation/ridge_thin_svd_sources.json').read_text())
    assert all(sha(p) == h for p, h in manifest['source_hashes'].items())
    out = args.report.parent/(args.report.stem+'_data')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(731)
    cases = []

    def add(x, y, alpha, kind, weight=None):
        y = np.asarray(y)
        if y.ndim == 1:
            y = y[:, None]
        cases.append(dict(x=x, y=y, alpha=np.atleast_1d(alpha), kind=kind, weight=weight))

    for m, n in [(1, 1), (1, 8), (8, 1), (4, 4), (3, 8), (8, 3), (6, 100)]:
        base = rng.randn(m, n)
        y = rng.randn(m)
        variants = [('random', base), ('zero', base*0)]
        if n > 1:
            duplicate = base.copy()
            duplicate[:, -1] = duplicate[:, 0]
            variants.append(('duplicate', duplicate))
            duplicate = base.copy()
            duplicate[:, -1] = duplicate[:, 0]+1e-12*rng.randn(m)
            variants.append(('near_duplicate', duplicate))
        variants.append(('scaled', base*np.geomspace(1, 1e-12, n)))
        for kind, x in variants:
            for alpha in [0., .1, 10.]:
                add(x, y, alpha, kind)
    for m, n in [(1, 1), (1, 3), (3, 1)]:
        base = np.ones((m, n)) if m*n == 1 else np.array([1., 2., -2.]).reshape(m, n)/3
        for scale in [0., np.nextafter(1e-15, 0), 1e-15, np.nextafter(1e-15, np.inf), 1e-100, 1e100, 1e200]:
            for alpha in [0., .7]:
                add(base*scale, np.arange(1., m+1), alpha, 'scalar_cutoff_or_extreme')
    for m, n in [(7, 3), (3, 9), (6, 6)]:
        x = rng.randn(m, n)
        y = rng.randn(m, 3)
        positive = .25+rng.rand(m)
        zero = positive.copy()
        zero[0] = 0
        for weight in [np.full(m, 2.), positive, zero]:
            for alpha in [np.array([0., .7, 2.]), np.array([.3])]:
                add(x, y, alpha, 'weighted_multi_target', weight)
    x = np.zeros((8, 100000))
    x[np.arange(8), np.arange(8)] = 1
    add(x, np.arange(8.)-3.5, .7, 'large_identity')
    assert len(cases) == 154

    def frame(c):
        x, y = c['x'], c['y']
        m, n = x.shape
        w = np.ones(m) if c['weight'] is None else c['weight']
        text = f"{m} {n} {y.shape[1]} {len(c['alpha'])} 0 {int(c['weight'] is not None)}\nsvd 1e-8 -1 0\n"
        for array in [x, y]:
            text += ''.join(' '.join(f'{v:.17g}' for v in row)+'\n' for row in array)
        return text+' '.join(f'{v:.17g}' for v in c['alpha'])+'\n'+' '.join(f'{v:.17g}' for v in w)+'\n'

    expected = []
    for c in cases:
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            coef, iterations = ridge_regression(c['x'], c['y'], c['alpha'], solver='svd',
                                               sample_weight=c['weight'], return_n_iter=True)
        assert iterations is None
        expected.append(np.asarray(coef).reshape(c['y'].shape[1], c['x'].shape[1]))
    analytic = np.zeros((1, 100000))
    analytic[0, :8] = (np.arange(8.)-3.5)/1.7
    assert np.allclose(expected[-1], analytic, rtol=0, atol=1e-12)
    inp, output = out/'input.txt', out/'output.txt'
    inp.write_text(''.join(map(frame, cases)))
    source = out/'source.json'
    source.write_text(json.dumps([x.tolist() for x in expected], indent=2)+'\n')
    metadata = out/'cases.json'
    metadata.write_text(json.dumps([dict(shape=list(c['x'].shape), targets=c['y'].shape[1],
                                       alpha=c['alpha'].tolist(), kind=c['kind'], weighted=c['weight'] is not None)
                                   for c in cases], indent=2)+'\n')
    with inp.open() as stdin, output.open('w') as stdout:
        run = subprocess.run([args.executable.resolve()], stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, text=True)
    native = out/'native.json'
    native.write_text(json.dumps(dict(returncode=run.returncode, stderr=run.stderr), indent=2)+'\n')
    assert run.returncode == 0, run.stderr
    rows = iter(output.read_text().splitlines())
    failures = []
    for i, (c, want) in enumerate(zip(cases, expected)):
        actual = np.array([np.fromstring(next(rows), sep=' ') for _ in range(want.shape[0])])
        iterations = np.fromstring(next(rows), sep=' ', dtype=int)
        assert actual.shape == want.shape
        if not np.allclose(actual, want, rtol=3e-8, atol=3e-8, equal_nan=True):
            failures.append(dict(case=i, field='coefficients', actual=actual.tolist(), expected=want.tolist()))
        if not np.array_equal(iterations, np.full(want.shape[0], -1)):
            failures.append(dict(case=i, field='iterations', actual=iterations.tolist()))
    assert next(rows, None) is None
    args.report.write_text(json.dumps(dict(cases=len(cases), groups=2*len(cases), failures=failures,
                                           sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                                           large_identity_checked=True, executable_sha256=sha(args.executable),
                                           validator_sha256=sha(__file__), source_hashes=manifest['source_hashes'],
                                           artifacts={str(p.resolve()): sha(p) for p in [inp, output, source, metadata, native]}),
                                      indent=2)+'\n')
    print(len(cases), 'public thin-SVD cases,', 2*len(cases), 'groups,', len(failures), 'strict differences')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
