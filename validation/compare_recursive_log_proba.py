"""Unmodified sklearn 1.6.1 RFE/RFECV log responses, including infinities.

Raw Source results, inputs, outputs and mismatch details are retained. A cache
is accepted only when its source, generator and fixture hashes match.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn import set_config
import sklearn.feature_selection._rfe as rfe_source
import sklearn.linear_model._logistic as logistic_source
import sklearn.naive_bayes as nb_source
import sklearn.tree._classes as tree_source

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed in [7, 42]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(60, 5))
        x[np.abs(x) < .25] = 0
        z = np.vstack([rng.normal(size=(7, 5)), np.full(5, 1.e4), np.full(5, -1.e4)])
        signal = 2*x[:, 1] - 1.1*x[:, 3]
        for kind in range(6):
            y = np.where(signal > 0, 9, -4) if kind < 3 else np.array([-4, 7, 9])[np.digitize(signal, [-.7, .7])]
            for storage in ([0] if kind % 3 == 2 else [0, 1, 2]):
                for cv in [0, 1]:
                    for weighted in [0, 1]:
                        w = 1 + (np.arange(len(x)) % 7)*.2 if weighted else None
                        yield dict(key=f'{seed}_{kind}_{storage}_{cv}_{weighted}', x=x, z=z,
                                   y=y, w=w, kind=kind, storage=storage, cv=cv)

def position_importance(model):
    return np.arange(1., model.theta_.shape[1]+1)

def source_case(c):
    convert = [np.asarray, csr_matrix, csc_matrix][c['storage']]
    base = [lambda: LogisticRegression(C=.8, max_iter=500, tol=1.e-10),
            lambda: DecisionTreeClassifier(random_state=7, max_depth=3), GaussianNB][c['kind'] % 3]()
    base.set_fit_request(sample_weight=True)
    base.set_score_request(sample_weight=False)
    params = dict(step=2, importance_getter=position_importance if c['kind'] % 3 == 2 else 'auto')
    model = RFECV(base, min_features_to_select=1, cv=3, **params) if c['cv'] else RFE(base, n_features_to_select=2, **params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(convert(c['x']), c['y'], **({} if c['w'] is None else dict(sample_weight=c['w'])))
        probability = model.predict_proba(convert(c['z']))
        logs = model.predict_log_proba(convert(c['z']))
    return dict(count=int(model.n_features_), support=model.support_.astype(int).tolist(),
                ranking=model.ranking_.tolist(), probability=probability.tolist(), logs=logs.tolist()), [str(w.message) for w in caught]

def write_input(c, path):
    with path.open('w') as f:
        f.write(f"{len(c['x'])} {c['x'].shape[1]} {len(c['z'])} {c['kind']} {c['cv']} {c['storage']} {int(c['w'] is not None)}\n")
        np.savetxt(f, c['y'][None, :], fmt='%d')
        if c['w'] is not None:
            np.savetxt(f, c['w'][None, :], fmt='%.17g')
        np.savetxt(f, c['x'], fmt='%.17g'); np.savetxt(f, c['z'], fmt='%.17g')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--reference-cache', type=Path)
    args = parser.parse_args(); out = args.results_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    assert sklearn.__version__ == '1.6.1', 'References target sklearn 1.6.1'
    set_config(enable_metadata_routing=True)
    sources = {str(Path(m.__file__).resolve()): sha(m.__file__) for m in [rfe_source, logistic_source, nb_source, tree_source]}
    generator = sha(__file__)
    cache = json.loads(args.reference_cache.read_text()) if args.reference_cache else None
    if cache:
        assert cache['source_hashes'] == sources and cache['generator_sha256'] == generator
    cases = list(fixtures())
    if cache:
        assert [c['key'] for c in cases] == [c['case'] for c in cache['cases']]
    report = dict(status='running', sklearn=sklearn.__version__, source_hashes=sources,
                  generator_sha256=generator, executable_sha256=sha(args.executable),
                  cases=[], failures=[], source_calls=0)
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    for index, c in enumerate(cases):
        path = out/(c['key']+'.txt'); write_input(c, path)
        record = dict(case=c['key'], input_sha256=sha(path))
        if cache:
            saved = cache['cases'][index]
            assert saved['input_sha256'] == record['input_sha256'], 'cache input mismatch'
            record.update(raw_reference=saved['raw_reference'], source_warnings=saved['source_warnings'])
        else:
            expected, messages = source_case(c); report['source_calls'] += 1
            record.update(raw_reference=expected, source_warnings=messages)
        actual = out/(c['key']+'_actual.txt')
        run = subprocess.run([str(args.executable.resolve()), str(path), str(actual)], capture_output=True, text=True)
        if run.returncode:
            (out/(c['key']+'_error.txt')).write_text(run.stdout+run.stderr)
            report['failures'].append(dict(case=c['key'], error='Native execution failed'))
        else:
            lines = iter(actual.read_text().splitlines()); row = lambda: np.fromstring(next(lines), sep=' ')
            got = dict(count=int(next(lines)), support=row().astype(int), ranking=row().astype(int),
                       probability=np.array([row() for _ in c['z']]), logs=np.array([row() for _ in c['z']]))
            assert list(lines) == [], c['key']; record['actual_sha256'] = sha(actual)
            for field, wanted in record['raw_reference'].items():
                try:
                    if field in ['count', 'support', 'ranking']:
                        np.testing.assert_array_equal(got[field], wanted)
                    else:
                        # assert_allclose compares signed infinities directly; no clipping or normalization.
                        np.testing.assert_allclose(got[field], wanted, atol=4.e-7, rtol=4.e-7, equal_nan=True)
                except AssertionError as error:
                    report['failures'].append(dict(case=c['key'], field=field, error=str(error)))
        report['cases'].append(record); save()
    report['status'] = 'failed' if report['failures'] else 'passed'; save()
    print(f"{len(cases)} raw cases; {len(report['failures'])} differences", flush=True)
    if report['failures']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
