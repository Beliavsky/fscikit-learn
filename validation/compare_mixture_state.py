"""Compare interleaved GaussianMixture fits/samples with sklearn 1.6.1.

Retain strict sampled-coordinate differences; do not sign-align SVD factors.
State probes use copies and test both the cached Gaussian and a full MT block.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import warnings

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture
from sklearn.mixture import _base, _gaussian_mixture

COVS = ['full', 'tied', 'diag', 'spherical']
INITS = ['kmeans', 'random', 'random_from_data', 'k-means++']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def expanded(values, cov, p, k):
    if cov == 'full':
        return values.transpose(1, 2, 0)
    if cov == 'tied':
        return np.repeat(values[:, :, None], k, axis=2)
    if cov == 'diag':
        return np.stack([np.diag(row) for row in values], axis=2)
    return np.stack([np.eye(p)*v for v in values], axis=2)


def suffix(rng):
    copy = np.random.RandomState()
    copy.set_state(rng.get_state())
    return [copy.normal(size=5), copy.randint(0, 2**32, size=630, dtype=np.uint32)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    args = ap.parse_args()
    assert sklearn.__version__ == '1.6.1'
    requests, expected, inventory = [], [], []
    rejected = {}
    fit_calls = sample_calls = 0
    warning_count = 0
    for cov, init, seed, warm, prime, explicit, limit, runs in itertools.product(
            COVS, INITS, [0, 17], [0, 1], [0, 1], [0, 1], [0, 1, 4], [1, 3]):
        if explicit and limit == 0:
            continue
        # Alternate dimension/sample sizes and restart/iteration limits.
        index = len(inventory)
        n, p, k = [(13, 1, 1), (19, 3, 3), (11, 5, 2)][index % 3]
        draws = [1, 7, 31][index % 3]
        data_rng = np.random.RandomState(200 + seed + p)
        x = data_rng.normal(size=(n, p)) + np.arange(n)[:, None] % 3
        q = data_rng.normal(size=(3, p))
        label = dict(cov=cov, init=init, seed=seed, warm=warm, prime=prime,
                     explicit=explicit, n=n, p=p, k=k, limit=limit, runs=runs, draws=draws)
        inventory.append(label)
        requests.append(' '.join(map(str, [n, p, k, seed, INITS.index(init)+1,
            COVS.index(cov)+1, limit, runs, warm, prime, explicit, draws]))+'\n'+
            '\n'.join(' '.join(map(str, row)) for row in np.vstack([x, q]))+'\n')
        rng = np.random.RandomState(seed)
        if prime:
            rng.normal()
        model = GaussianMixture(n_components=k, covariance_type=cov, init_params=init,
            random_state=rng, warm_start=bool(warm), max_iter=limit, n_init=runs,
            tol=1.e-4, reg_covar=1.e-4)
        if explicit:
            model.weights_init = np.full(k, 1/k)
            model.means_init = x[:k].copy()
            model.precisions_init = (np.repeat(np.eye(p)[None, :, :], k, axis=0)
                if cov == 'full' else np.eye(p) if cov == 'tied' else
                np.ones((k, p)) if cov == 'diag' else np.ones(k))
        fields = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for stage in range(2):
                if stage == 0:
                    model.fit(x)
                    fit_labels = model.predict(x)
                else:
                    fit_labels = model.fit_predict(x)
                fit_calls += 1
                numerical = [np.array([model.lower_bound_]), model.weights_, model.means_]
                numerical += [expanded(getattr(model, attr), cov, p, k) for attr in
                    ('covariances_', 'precisions_', 'precisions_cholesky_')]
                numerical += [model.score_samples(q), model.predict_proba(q)]
                fields += [('marker', 'FIT'), ('meta', [model.n_iter_, int(model.converged_)]),
                    ('fit_numerical', np.concatenate([a.ravel(order='F') for a in numerical])),
                    ('fit_labels', fit_labels)]
                fields += list(zip(['state_normal', 'state_raw'], suffix(rng)))
                for _ in range(2):
                    sample_calls += 1
                    try:
                        sample, labels = model.sample(draws)
                    except ValueError as error:
                        rejected[index] = str(error)
                        break
                    fields += [('marker', 'SAMPLE'), ('samples', sample.ravel(order='F')),
                               ('sample_labels', labels)]
                    fields += list(zip(['state_normal', 'state_raw'], suffix(rng)))
                if index in rejected:
                    break
        warning_count += len(caught)
        expected.append(fields)
    failures, comparisons, state_checks = [], 0, 0
    native_hash = hashlib.sha256()
    # Bounded file-backed frames avoid Windows large-pipe truncation.
    # Expected error-stop cases run separately, retaining their fitted values
    # and RNG probes before the intended sampling rejection.
    good = [i for i in range(len(requests)) if i not in rejected]
    batches = [good[start:start+16] for start in range(0, len(good), 16)]
    batches += [[i] for i in rejected]
    for batch in batches:
        with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as output:
            proc = subprocess.run([args.executable], input=''.join(requests[i] for i in batch),
                text=True, stdout=output, stderr=subprocess.PIPE)
            output.seek(0)
            text = output.read()
        if batch[0] in rejected:
            assert proc.returncode != 0 and 'mixture sampling weights must lie in [0,1]' in text, (batch, text, proc.stderr)
            assert 'SIGFPE' not in proc.stderr and 'Fortran runtime error' not in proc.stderr
        else:
            assert proc.returncode == 0, (batch, proc.stderr, text[-2000:])
        native_hash.update(text.encode())
        lines = iter(text.splitlines())
        for index in batch:
            for field, want in expected[index]:
                line = next(lines)
                if field == 'marker':
                    assert line == want
                    continue
                actual = np.fromstring(line, sep=' ')
                want = np.asarray(want)
                comparisons += 1
                state_checks += field.startswith('state_')
                exact = field in ['meta', 'fit_labels', 'sample_labels', 'state_raw', 'state_normal']
                try:
                    if exact:
                        np.testing.assert_array_equal(actual, want)
                    else:
                        np.testing.assert_allclose(actual, want, atol=3.e-8, rtol=3.e-8)
                except AssertionError:
                    failures.append(dict(case=index, field=field, actual=actual.tolist(), expected=want.tolist()))
        tail = list(lines)
        if batch[0] in rejected:
            assert len(tail) == 1 and 'mixture sampling weights must lie in [0,1]' in tail[0]
        else:
            assert not tail
    report = dict(cases=len(inventory), fits=fit_calls, sample_calls=sample_calls,
        matching_sampling_rejections=rejected,
        comparisons=comparisons, state_checks=state_checks, failures=failures, inventory=inventory,
        source_warnings=warning_count, input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),
        native_output_sha256=native_hash.hexdigest(), executable_sha256=sha(args.executable),
        validator_sha256=sha(__file__), sklearn=sklearn.__version__, numpy=np.__version__,
        source_sha256={p:sha(p) for p in [_base.__file__, _gaussian_mixture.__file__]})
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['failures', 'inventory']}, indent=2))
    print('Strict failures:', len(failures), 'state failures:', sum(f['field'].startswith('state_') for f in failures))
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
