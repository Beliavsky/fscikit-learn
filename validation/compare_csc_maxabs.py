"""CSC MaxAbsScaler/maxabs_scale state, format and input mutation audit."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.preprocessing import MaxAbsScaler, maxabs_scale
from compare_csr_projections import sparse
def put(fields, prefix, array):
    # Freeze each observation before later fitting can canonicalize its buffer.
    sparse = sp.issparse(array)
    fields.update({prefix+'_shape': array.shape,
                   prefix+'_ptr': array.indptr.copy()+1 if sparse else [],
                   prefix+'_idx': array.indices.copy()+1 if sparse else [],
                   prefix+'_data': array.data.copy() if sparse else array.copy()})


def config(**kwargs):
    return dict(seed=0, style=1, p=3, fit=1, batch=1, query=1, stream=1, axis=0,
                scenario='random', action=0, tail=0, mode=0) | kwargs


def fixtures():
    for seed, style, fit, query, stream, axis in itertools.product([0, 42], range(4), [0, 1, 2], [0, 1], [0, 1], [0, 1]):
        yield config(seed=seed, style=style, fit=fit, query=query, stream=stream, axis=axis)
    for scenario, style, axis in itertools.product(['zero', 'tiny', 'allnan', 'missing', 'threshold',
            'threshold_at', 'threshold_above', 'batchnan', 'recover_nan'], [1, 2, 3], [0, 1]):
        yield config(scenario=scenario, style=style, axis=axis)
    for fit, batch, query in itertools.product([0, 1], [0, 1], [0, 1]): yield config(fit=fit, batch=batch, query=query)
    for action, style, axis in itertools.product([1, 2], [1, 2], [0, 1]): yield config(action=action, style=style, axis=axis)
    for tail, axis in itertools.product([1, 2, 3, 4], [0, 1]): yield config(tail=tail, axis=axis)
    for style, axis in itertools.product([1, 2, 3], [0, 1]): yield config(action=4, style=style, axis=axis)
    for action, axis in itertools.product([0, 4, 5], [0, 1]): yield config(action=action, scenario='overflow', style=2, stream=0, axis=axis)
    for scenario in ['empty_fit', 'infinite_fit', 'infinite_batch', 'infinite_query', 'batch_width', 'query_width', 'bad_axis']:
        yield config(scenario=scenario, axis=2 if scenario == 'bad_axis' else 0)
    yield config(mode=1)


def inputs(c):
    arrays = [sparse(c['p'], n, c['style'], c['seed']+i).T for i, n in enumerate([7, 3, 4])]
    if c['seed'] % 2 == 0: arrays = [sp.csc_array(x) for x in arrays]
    values = dict(zero=0., tiny=1.e-310, allnan=np.nan, threshold=2.e-15,
                  threshold_at=10*np.finfo(float).eps, threshold_above=np.nextafter(10*np.finfo(float).eps, np.inf), overflow=1.e308)
    if c['scenario'] in values:
        for x in arrays: x.data[:] = values[c['scenario']]
    if c['scenario'] == 'missing':
        for x in arrays: x.data[::3] = np.nan
    if c['scenario'] == 'batchnan': arrays[1].data[:] = np.nan
    if c['scenario'] == 'recover_nan': arrays[0].data[:] = np.nan
    if c['scenario'] == 'empty_fit': arrays[0] = sp.csc_matrix((0, c['p']))
    if c['scenario'].startswith('infinite_'): arrays[['infinite_fit', 'infinite_batch', 'infinite_query'].index(c['scenario'])].data[0] = np.inf
    if c['scenario'] == 'batch_width': arrays[1] = arrays[1][:, :-1]
    if c['scenario'] == 'query_width': arrays[2] = arrays[2][:, :-1]
    if c['tail']:
        target = arrays[2] if c['tail'] == 4 else arrays[0]
        if c['tail'] == 3:
            target.sort_indices(); target.sum_duplicates()
        tail = [99., -0.] if c['tail'] in (1, 3) else [np.inf] if c['tail'] == 4 else [np.nan]
        target.indices = np.r_[target.indices, np.zeros(len(tail), dtype=target.indices.dtype)]
        target.data = np.r_[target.data, tail]
    return arrays


def oracle(c, arrays):
    x, b, q = [a if kind else a.toarray() for a, kind in zip(arrays, [c['fit'], c['batch'], c['query']])]
    model = MaxAbsScaler(); fields = {}
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        if c['mode'] == 1: model.transform(q)
        if c['action'] == 4:
            put(fields, 'free', maxabs_scale(arrays[0], axis=c['axis'])); put(fields, 'free_input', arrays[0]); return fields
        if c['fit'] == 2: model.fit_transform(x)
        else: model.fit(x)
        if c['stream']: model.partial_fit(b)
        if c['action'] == 1: model.scale_[:] = 0
        if c['action'] == 2: model.scale_ *= -1
        fields.update(maximum=model.max_abs_.copy(), scale=model.scale_.copy(), metadata=[model.n_features_in_, model.n_samples_seen_])
        if c['action'] == 5:
            put(fields, 'fit_input', arrays[0]); put(fields, 'batch_input', arrays[1]); return fields
        mapped = model.transform(q); put(fields, 'mapped', mapped); put(fields, 'inverse', model.inverse_transform(mapped))
        put(fields, 'free', maxabs_scale(x, axis=c['axis']))
        fields['vector'] = maxabs_scale(x.ravel(order='F'), axis=c['axis']) if not sp.issparse(x) else []
        for label, a in zip(['fit_input', 'batch_input', 'query_input'], arrays): put(fields, label, a)
        fields['rng_preserved'] = [1]
        model.fit(arrays[2]); fields['refit'] = [model.n_features_in_, model.n_samples_seen_]
        fields['refit_maximum'] = model.max_abs_.copy(); put(fields, 'refit_input', arrays[2])
    return fields


def run(executable, report):
    import sklearn.preprocessing._data as source
    import sklearn.utils.sparsefuncs as funcs
    import sklearn.utils.fixes as fixes
    import compare_csr_projections as shared
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__).resolve(), Path(shared.__file__),
              *[Path(m.__file__) for m in [source, funcs, fixes]] ]}
    records = []; groups = 0
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-maxabs-inputs-') as directory:
        inp = Path(directory)/'input.txt'; out = Path(directory)/'output.txt'
        for number, c in enumerate(fixtures()):
            arrays = inputs(c)
            rows = ['1', ' '.join(map(str, [c['fit'], c['batch'], c['query'], c['stream'], c['axis'], c['mode'], c['action']]))]
            for a in arrays:
                rows += [f'{a.shape[0]} {a.shape[1]} {len(a.data)}', ' '.join(map(str, a.indptr+1)),
                         ' '.join(map(str, a.indices+1)), ' '.join(format(v, '.17g') for v in a.data)]
            inp.write_text('\n'.join(rows)+'\n'); error = None; expected = None
            try: expected = oracle(c, arrays)
            except (ValueError, TypeError, AssertionError) as problem: error = str(problem)
            native = subprocess.run([str(executable), str(inp), str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences = []; errors = {}
            if bool(error) != bool(native.returncode): differences.append('rejection')
            if error is not None and native.returncode and ('fscikit-learn:' not in native.stdout or 'SIGFPE' in native.stderr): differences.append('guard diagnostic')
            if error is None and native.returncode == 0:
                lines = iter(out.read_text().splitlines()); actual = {}
                for line in lines:
                    words = line.split()
                    if words and words[0] not in ['BEGIN', 'END']:
                        value = np.fromstring(next(lines), sep=' '); assert len(value) == int(words[1]); actual[words[0]] = value
                assert actual.keys() == expected.keys(), (number, actual.keys(), expected.keys())
                for field, wanted in expected.items():
                    wanted = np.asarray(wanted).ravel(order='F'); value = actual[field]; groups += 1
                    if not np.array_equal(value, wanted, equal_nan=True):
                        differences.append(field)
                        if value.shape == wanted.shape:
                            finite = np.isfinite(value) & np.isfinite(wanted)
                            errors[field] = float(np.max(abs(value[finite]-wanted[finite]), initial=0))
                    elif not np.array_equal(np.signbit(value[wanted == 0]), np.signbit(wanted[wanted == 0])): differences.append(field+' zero signs')
            records.append(dict(case=number, config=c, source_error=error, differences=differences, max_abs_errors=errors,
                                stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), comparison_groups=groups, failures=failures,
        paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records), records=records,
        inputs_sha256=frozen, versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('CSC MaxAbsScaler:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report))
