"""StandardScaler CSC fit/stream/query lifecycle against installed sklearn."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import StandardScaler
from compare_robust import matrix, put


def fixtures():
    for seed, style, std, wm, vm in itertools.product([0, 42], [1, 2], [0, 1], [0, 1, 2], [-1, 0, 1, 2]):
        yield dict(seed=seed, style=style, p=3, fit=2 if seed else 1, batch=-1 if vm < 0 else 1, query=1,
                   std=std, wm=wm, vm=max(vm, 0), scenario='random', center=0, tail=0)
    for scenario, std, style in itertools.product(['missing', 'allnan', 'zero', 'tiny', 'large', 'overflow',
            'negative', 'zero_weight', 'fractional', 'scalar_nan', 'scalar_inf', 'scalar_ninf'], [0, 1], [1, 2]):
        yield dict(seed=7, style=style, p=3, fit=1, batch=1, query=1, std=std,
                   wm=2 if scenario.startswith('scalar_') else 1, vm=0, scenario=scenario, center=0, tail=0)
    for fit, batch, query, std in itertools.product([0, 1], [0, 1], [0, 1], [0, 1]):
        if not (fit or batch or query): continue
        yield dict(seed=13, style=2, p=3, fit=fit, batch=batch, query=query, std=std, wm=1, vm=1,
                   scenario='random', center=0, tail=0)
    for tail in [1, 2, 3, 4]:
        yield dict(seed=31, style=1, p=3, fit=1, batch=1, query=1, std=1, wm=0, vm=0,
                   scenario='random', center=0, tail=tail)
    for scenario in ['empty_fit', 'infinite_fit', 'infinite_batch', 'infinite_query', 'bad_weight', 'batch_width', 'query_width', 'center']:
        yield dict(seed=0, style=1, p=3, fit=1, batch=1, query=1, std=1, wm=0, vm=0,
                   scenario=scenario, center=int(scenario == 'center'), tail=0)


def inputs(c):
    arrays = [matrix(c['p'], n, c['style'], c['seed']+i).T for i, n in enumerate([9, 7, 5])]
    if c['seed'] % 2: arrays = [sp.csc_array(x) for x in arrays]
    for x in arrays[:2]:
        if c['scenario'] == 'missing': x.data[::3] = np.nan
        if c['scenario'] == 'allnan': x.data[:] = np.nan
        if c['scenario'] == 'zero': x.data[:] = 0
        if c['scenario'] == 'tiny': x.data *= 1.e-160
        if c['scenario'] == 'large': x.data = x.data*1.e140+1.e150
        if c['scenario'] == 'overflow': x.data[:] = 1.e308
    w = [np.random.default_rng(c['seed']+i+20).uniform(.1, 2, x.shape[0]) for i, x in enumerate(arrays[:2])]
    if c['scenario'] == 'negative': w[0][::2] *= -1
    if c['scenario'] == 'zero_weight': w[0][:] = 0
    if c['scenario'] == 'fractional': w[0][:] = .15
    if c['scenario'].startswith('scalar_'): w[0][:] = dict(scalar_nan=np.nan, scalar_inf=np.inf, scalar_ninf=-np.inf)[c['scenario']]
    if c['scenario'] == 'empty_fit': arrays[0] = sp.csc_matrix((0, c['p'])); w[0] = np.empty(0)
    if c['scenario'].startswith('infinite_'): arrays[['infinite_fit', 'infinite_batch', 'infinite_query'].index(c['scenario'])].data[0] = np.inf
    if c['scenario'] == 'bad_weight': c['wm'] = 1; w[0][0] = np.nan
    if c['scenario'] == 'batch_width': arrays[1] = arrays[1][:, :-1]
    if c['scenario'] == 'query_width': arrays[2] = arrays[2][:, :-1]
    if c['tail']:
        x = arrays[2 if c['tail'] == 4 else 0]
        tail = [7., -0., np.nan] if c['tail'] == 1 else [np.inf] if c['tail'] in (2, 4) else [1.e308]
        x.indices = np.r_[x.indices, np.zeros(len(tail), dtype=x.indices.dtype)]; x.data = np.r_[x.data, tail]
    return arrays, w


def oracle(c, arrays, weights):
    kinds = [c['fit'], c['batch'], c['query']]
    x, b, q = [a if kind else a.toarray() for a, kind in zip(arrays, kinds)]
    model = StandardScaler(with_mean=bool(c['center']), with_std=bool(c['std'])); f = {}
    def snapshot(prefix):
        for name in ['mean', 'var', 'scale']: f[prefix+name] = [] if getattr(model, name+'_') is None else getattr(model, name+'_').copy()
        n = np.asarray(model.n_samples_seen_); f[prefix+'counts'] = np.broadcast_to(n, (c['p'],)).copy()
        f[prefix+'metadata'] = [model.n_features_in_, int(n.ndim == 0), int(n.dtype.kind == 'f')]
    def weight(mode, w): return None if mode == 0 else w if mode == 1 else w[0]
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        if c['fit'] == 2: model.fit_transform(x, sample_weight=weight(c['wm'], weights[0]))
        else: model.fit(x, sample_weight=weight(c['wm'], weights[0]))
        snapshot('fit_')
        if c['batch'] >= 0: model.partial_fit(b, sample_weight=weight(c['vm'], weights[1]))
        snapshot('batch_'); put(f, 'query', model.transform(q)); put(f, 'inverse', model.inverse_transform(q))
        f['preserved'] = [1]*4
        model.fit(arrays[2].toarray()); snapshot('refit_')
    return f


def replay_csc(c, arrays, weights, actual):
    """Verify new CSC work from the existing dense backend's actual state."""
    model = StandardScaler(with_mean=bool(c['center']), with_std=bool(c['std']))
    prefix = 'fit_' if c['batch'] == 1 else 'batch_'
    for name in ['mean', 'var', 'scale']:
        value = actual[prefix+name]; setattr(model, name+'_', value.copy() if value.size else None)
    metadata = actual[prefix+'metadata']; n = actual[prefix+'counts'].copy()
    n = n.astype(np.float64 if metadata[2] else np.int64)
    model.n_samples_seen_ = n[0] if metadata[1] else n
    model.n_features_in_ = int(metadata[0]); expected = {}
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        if c['batch'] == 1:
            w = None if c['vm'] == 0 else weights[1] if c['vm'] == 1 else weights[1][0]
            model.partial_fit(arrays[1], sample_weight=w)
            for name in ['mean', 'var', 'scale']: expected['batch_'+name] = getattr(model, name+'_')
            n = np.asarray(model.n_samples_seen_)
            expected['batch_counts'] = np.broadcast_to(n, (c['p'],)).copy()
            expected['batch_metadata'] = [model.n_features_in_, int(n.ndim == 0), int(n.dtype.kind == 'f')]
        q = arrays[2] if c['query'] else arrays[2].toarray()
        put(expected, 'query', model.transform(q)); put(expected, 'inverse', model.inverse_transform(q))
    differences = []
    for field, wanted in expected.items():
        wanted = np.asarray(wanted).ravel(order='F'); value = actual[field]
        if not np.array_equal(value, wanted, equal_nan=True): differences.append(field)
        elif not np.array_equal(np.signbit(value[wanted == 0]), np.signbit(wanted[wanted == 0])): differences.append(field+' zero signs')
    return differences


def run(executable, report):
    import sklearn.preprocessing._data as source
    import sklearn.utils.sparsefuncs as sparsefuncs
    import sklearn.utils.validation as validation
    import compare_robust as shared
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__).resolve(), Path(shared.__file__),
              *[Path(m.__file__) for m in [source, sparsefuncs, validation]],
              Path(sklearn.__file__).parent/'utils/sparsefuncs_fast.pyx']}
    records = []; groups = 0
    # Explicitly retain pre-existing dense reduction/BLAS differences. These
    # are never relabeled exact or accepted through widened tolerances.
    known_dense_cases = {145, 147, 149, 151, 153}
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-standard-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, config in enumerate(fixtures()):
            c = config.copy(); arrays, weights = inputs(c)
            rows = ['1', ' '.join(map(str, [c['fit'], c['batch'], c['query'], c['center'], c['std'], c['wm'], c['vm'], c['center'], c['std']]))]
            for a in arrays:
                rows += [f'{a.shape[0]} {a.shape[1]} {len(a.data)}', ' '.join(map(str, a.indptr+1)),
                         ' '.join(map(str, a.indices+1)), ' '.join(format(v, '.17g') for v in a.data)]
            rows += [' '.join(format(v, '.17g') for v in w) for w in weights]
            inp.write_text('\n'.join(rows)+'\n'); expected = None; error = None
            try: expected = oracle(c, arrays, weights)
            except (ValueError, TypeError, OverflowError, AttributeError) as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []; maxima = {}; ulps = {}; replay = None
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is not None and native.returncode and ('fscikit-learn:' not in native.stdout or 'SIGFPE' in native.stderr): differences.append('guard diagnostic')
            if error is None and native.returncode == 0:
                lines = iter(out.read_text().splitlines()); actual = {}
                for line in lines:
                    words = line.split()
                    if not words or words[0] in ['BEGIN', 'END']: continue
                    value = np.fromstring(next(lines), sep=' '); assert len(value) == int(words[1]); actual[words[0]] = value
                assert actual.keys() == expected.keys()
                for field, wanted in expected.items():
                    wanted = np.asarray(wanted).ravel(order='F'); value = actual[field]; groups += 1
                    if not np.array_equal(value, wanted, equal_nan=True):
                        differences.append(field)
                        if value.shape == wanted.shape:
                            finite = np.isfinite(value) & np.isfinite(wanted)
                            maxima[field] = float(np.max(abs(value[finite]-wanted[finite]), initial=0))
                            spacing = np.abs(np.spacing(np.abs(wanted[finite])))
                            ulps[field] = float(np.max(abs(value[finite]-wanted[finite])/spacing, initial=0))
                    elif not np.array_equal(np.signbit(value[wanted == 0]), np.signbit(wanted[wanted == 0])): differences.append(field+' zero signs')
            strict_differences = differences.copy()
            if differences and number in known_dense_cases and error is None and native.returncode == 0:
                allowed = {'fit_mean', 'fit_var', 'fit_scale', 'fit_counts', 'batch_mean', 'batch_var',
                           'batch_scale', 'batch_counts', 'query_data', 'inverse_data'}
                assert c['seed'] == 13 and c['std'] == 1 and (c['fit'] == 0 or c['batch'] == 0)
                assert set(differences) <= allowed, (number, differences)
                assert max(ulps.values(), default=0) <= 8, (number, ulps)
                for field in differences:
                    wanted = np.asarray(expected[field]).ravel(order='F')
                    assert np.array_equal(np.isnan(actual[field]), np.isnan(wanted))
                    assert np.array_equal(np.isfinite(actual[field]), np.isfinite(wanted))
                replay = replay_csc(c, arrays, weights, actual)
                if not replay: differences = []
            records.append(dict(case=number, config=c, source_error=error, differences=differences,
                                strict_differences=strict_differences, dense_state_replay_differences=replay,
                                max_abs_errors=maxima, max_ulp_errors=ulps,
                                stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    strict_cases = [t['case'] for t in records if t['strict_differences']]
    assert set(strict_cases) == known_dense_cases, strict_cases
    report.write_text(json.dumps(dict(configurations=len(records), comparison_groups=groups, failures=failures,
        strict_difference_cases=strict_cases, exact_configurations=len(records)-len(strict_cases),
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC StandardScaler:', len(records), 'cases; unexplained differences:', failures,
          '; retained dense differences:', strict_cases, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
