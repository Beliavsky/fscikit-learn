"""Compare matrix-callable kernel regression/outlier fits with unmodified sklearn inputs."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.svm import SVR, NuSVR, OneClassSVM


def arrays(case):
    rng = np.random.RandomState(43 + case['seed'])
    x = rng.normal(size=(24, 3)); x[::3, 2] = 0
    query = rng.normal(size=(7, 3))
    target = np.sin(x[:, 0]) + .3*x[:, 1]
    weights = 1 + np.arange(24) % 2 / 10
    weights[[0, 7]] = 0
    return x, target, weights, query


def kernel(kind):
    def matrix(a, b):
        if hasattr(a, 'toarray'): a = a.toarray()
        if hasattr(b, 'toarray'): b = b.toarray()
        if kind == 0: return np.exp(-.4*np.sum((a[:, None, :] - b[None, :, :])**2, axis=2))
        return (.2*np.sum(a[:, None, :]*b[None, :, :], axis=2) + .7)**2
    return matrix


def encode(case):
    x, target, weights, query = arrays(case)
    keys = ['family', 'limit', 'storage', 'weighted', 'shrinking', 'kind']
    return f'{len(x)} {x.shape[1]} {len(query)} ' + ' '.join(str(case[k]) for k in keys) + '\n' + ''.join(
        ' '.join(format(v, '.17g') for v in a.ravel(order='F')) + '\n' for a in [x, target, weights, query])


def oracle(case):
    x, target, weights, query = arrays(case)
    if case['storage']: x, query = csr_matrix(x), csr_matrix(query)
    options = dict(kernel=kernel(case['kind']), tol=1e-6, max_iter=case['limit'], shrinking=bool(case['shrinking']))
    if case['family'] == 0: model = SVR(C=1.3, epsilon=.1, **options)
    elif case['family'] == 1: model = NuSVR(C=1.3, nu=.2, **options)
    else: model = OneClassSVM(nu=.2, **options)
    kw = dict(sample_weight=weights) if case['weighted'] else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if case['family'] == 2: model.fit(x, **kw)
        else: model.fit(x, target, **kw)
    prediction = model.predict(query)
    decision = model.decision_function(query) if case['family'] == 2 else prediction
    samples = model.score_samples(query) if case['family'] == 2 else prediction
    original = np.flatnonzero(weights > 0)[model.support_] if case['weighted'] else model.support_
    assert model.support_vectors_.shape == (0, 0) and model._gamma == 0
    return dict(support=model.support_.tolist(), original=original.tolist(), dual=model.dual_coef_.ravel().tolist(),
                prediction=prediction.tolist(), decision=decision.tolist(), samples=samples.tolist(),
                meta=[int(model.n_iter_), model.fit_status_, model._gamma, model.intercept_[0], -model.intercept_[0]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(); root = Path(__file__).resolve().parents[1]
    import sklearn.svm._base, sklearn.svm._classes, sklearn.svm._libsvm
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = [Path(__file__), args.executable, root/'app/reference_callable_svm_driver.f90',
             root/'src/sklearn_model_kernels.f90', root/'src/sklearn_kernel_svm.f90',
             *[Path(m.__file__) for m in [sklearn.svm._base, sklearn.svm._classes, sklearn.svm._libsvm]]]
    frozen = {str(p.resolve()): sha(p) for p in files}
    records = []
    for values in itertools.product(range(3), [-1, 0, 1, 9], range(2), range(2), range(2), range(2), range(3)):
        case = dict(zip(['family', 'limit', 'storage', 'weighted', 'shrinking', 'kind', 'seed'], values))
        records.append(dict(config=case, source=oracle(case), differences=[]))
    with tempfile.TemporaryDirectory(prefix='fsklearn-callable-svm-inputs-') as directory:
        inp, output = Path(directory)/'input.txt', Path(directory)/'output.txt'
        inp.write_text(str(len(records)) + '\n' + ''.join(encode(r['config']) for r in records))
        process = subprocess.run([str(args.executable.resolve()), str(inp), str(output)], stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True)
        assert process.returncode == 0, (process.stdout, process.stderr)
        lines = output.read_text().splitlines(); assert len(lines) == 7*len(records)
        for i, record in enumerate(records):
            block = lines[7*i:7*i+7]
            header = np.fromstring(block[0], sep=' ')
            assert header[0] == i+1
            native = {key: np.fromstring(line, sep=' ').tolist() for key, line in zip(
                ['support', 'original', 'dual', 'prediction', 'decision', 'samples'], block[1:])}
            native['support'] = (np.asarray(native['support'])-1).tolist()
            native['original'] = (np.asarray(native['original'])-1).tolist()
            native['meta'] = header[2:].tolist(); record['native'] = native
            for key, expected in record['source'].items():
                actual = native[key]
                if key in ['support', 'original'] or (key == 'prediction' and record['config']['family'] == 2):
                    passed = np.array_equal(actual, expected)
                elif key == 'meta':
                    passed = np.array_equal(actual[:3], expected[:3]) and np.allclose(actual[3:], expected[3:], rtol=3e-6, atol=3e-6)
                else:
                    passed = np.asarray(actual).shape == np.asarray(expected).shape and np.allclose(actual, expected, rtol=3e-6, atol=3e-6)
                if not passed: record['differences'].append(key)
    assert frozen == {p: sha(p) for p in frozen}
    failures = [i for i, record in enumerate(records) if record['differences']]
    args.report.write_text(json.dumps(dict(configurations=len(records), records=records, failures=failures,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__),
        rtol=3e-6, atol=3e-6), indent=2)+'\n')
    print('Callable SVM:', len(records), 'configurations; failures:', failures, flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__': main()
