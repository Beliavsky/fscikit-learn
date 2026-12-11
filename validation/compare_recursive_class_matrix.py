"""Raw sklearn 1.6.1 references for recursive matrix classification.

Source outputs are retained unchanged. When a one-response base returns
a vector, its values are compared with the single column of the native typed
predict_matrix adapter, with both ranks recorded explicitly. No numerical
normalization, clipping, tie correction or reference replacement is applied.
"""
from pathlib import Path
import argparse, hashlib, inspect, json, os, subprocess, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, scipy, sklearn
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import get_scorer, get_scorer_names, accuracy_score
from sklearn.utils.metadata_routing import MetadataRequest
import sklearn.feature_selection._rfe as rfe_source
import sklearn.metrics._regression as metric_source
import sklearn.metrics._scorer as scorer_source

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
METRICS = sorted(get_scorer_names())

def base_model(kind):
    return [lambda: DecisionTreeClassifier(max_depth=4, random_state=7),
            lambda: RandomForestClassifier(n_estimators=5, max_depth=4, random_state=7, bootstrap=False, max_features=1.),
            lambda: RidgeClassifier(alpha=.4, solver='lsqr', tol=1.e-10, max_iter=1000)][kind]()

def fixtures():
    cases = []
    for seed, p in [(7, 6), (42, 7)]:
        rng = np.random.default_rng(seed); n = 48; m = 7
        x = rng.normal(size=(n, p)); z = rng.normal(size=(m, p))
        x[np.abs(x) < .2] = 0; z[np.abs(z) < .2] = 0
        def response(t, mode):
            signal = np.column_stack([t[:, 1]+.3*t[:, 4], t[:, 3]-.2*t[:, 1], t[:, 4]+.3*t[:, 2]])
            if mode == 1: return np.digitize(signal, [-.4, .4])
            y = (signal > 0).astype(int)
            if mode == 2: y = np.where(y, 9, -4)
            if mode == 3: y[:, -1] = 0
            return y
        def add(key, kind=0, outputs=2, storage=0, cv=0, weighted=0, score_weighted=0, scoring='auto',
                role=0, operation=0, callback=0, folds=None, mode=0, score=True, response_kind=None):
            if cv and score_weighted and scoring == 'auto' and not callback: scoring = 'accuracy'
            public_weighted = score and not (cv and scoring == 'auto' and not callback) and (scoring != 'neg_max_error' or weighted or score_weighted)
            if response_kind is None: response_kind = 2 if kind == 2 else 1
            cases.append(dict(case=f'{seed}_{key}', x=x, z=z, y=response(x, mode)[:, :outputs], truth=response(z, mode)[:, :outputs],
                              kind=kind, storage=storage, cv=cv, weighted=weighted, score_weighted=score_weighted,
                              scoring=scoring, role=role, operation=operation, callback=callback, folds=folds,
                              public_weighted=int(public_weighted), score=int(score), response_kind=response_kind,
                              w=1+(np.arange(n) % 7)*.2, sw=.5+(np.arange(n) % 5)*.3, qw=1+(np.arange(m) % 3)*.4))
        for kind in range(3):
            for outputs in [1, 2, 3]:
                for storage in [0, 1, 2]:
                    for cv in [0, 1]:
                        for weighted in [0, 1]:
                            add(f'base_{kind}_{outputs}_{storage}_{cv}_{weighted}', kind, outputs, storage, cv, weighted,
                                weighted if cv else 0, operation=int((storage+kind+weighted) % 3 == 0))
        if seed == 7:
            for kind in [0, 2]:
                for outputs in [1, 2, 3]:
                    for scoring in METRICS:
                        add(f'scorer_{kind}_{outputs}_{scoring}', kind=kind, outputs=outputs, cv=1, scoring=scoring)
        folds = [(np.r_[np.arange(35, -1, -1), 3, 3], np.r_[np.arange(47, 33, -2), 34]),
                 (np.arange(0, 48, 2), np.arange(47, 0, -2))]
        for storage in [0, 1, 2]:
            for outputs in [1, 2, 3]:
                add(f'callback_{storage}_{outputs}', outputs=outputs, storage=storage, cv=1, weighted=1, score_weighted=1,
                    scoring='accuracy', callback=1, folds=folds, operation=1)
                add(f'empty_test_{storage}_{outputs}', outputs=outputs, storage=storage, cv=1, callback=2,
                    folds=[(np.arange(48), np.array([], dtype=int))])
        for kind in [0, 2]:
            for cv in [0, 1]:
                for role in [1, 3, 4]:
                    add(f'graph_{kind}_{cv}_{role}', kind=kind, cv=cv, role=role,
                        scoring='f1_micro' if cv else 'auto')
        for kind in [0, 1]:
            for outputs in [2, 3]:
                for mode in [1, 2, 3]:
                    for storage in [0, 1, 2]:
                        add(f'prediction_{kind}_{outputs}_{mode}_{storage}', kind=kind, outputs=outputs,
                            mode=mode, storage=storage, score=False)
                    add(f'varied_score_{kind}_{outputs}_{mode}', kind=kind, outputs=outputs, mode=mode, cv=1,
                        scoring='r2' if mode == 1 else 'roc_auc')
        add('ridge_no_proba', kind=2, response_kind=1)
    return cases

def source_case(c):
    messages = []; phase = 'configure'
    try:
        base = base_model(c['kind']); request = MetadataRequest(owner='matrix_callback')
        request.score.add_request(param='sample_weight', alias='cv_sample_weight' if c['score_weighted'] else False)
        def custom(model, x, y, sample_weight=None):
            if c['callback'] == 2:
                return 42.
            return float(accuracy_score(y, model.predict(x), sample_weight=sample_weight)-.001*x.shape[1]+(.125 if isinstance(model, RFECV) else 0))
        custom.get_metadata_routing = lambda: request
        with sklearn.config_context(enable_metadata_routing=True):
            base.set_fit_request(sample_weight=True)
            base.set_score_request(sample_weight='cv_sample_weight' if c['score_weighted'] else False)
            scorer = None if c['scoring'] == 'auto' else get_scorer(c['scoring']).set_score_request(sample_weight='cv_sample_weight' if c['score_weighted'] else False)
        if c['callback']:
            scorer = custom
        selector = RFECV(base, step=2, min_features_to_select=1, cv=c['folds'] if c['folds'] is not None else 3,
                         scoring=scorer) if c['cv'] else RFE(base, step=2, n_features_to_select=3)
        model = selector
        if c['role'] in [1, 2, 4]:
            model = Pipeline([('select', selector)]+([('reg', Ridge(alpha=.3, solver='lsqr', tol=1.e-10, max_iter=1000))] if c['role'] == 2 else []))
        if c['role'] >= 3:
            axis = ('select__' if c['role'] == 4 else '')+('min_features_to_select' if c['cv'] else 'n_features_to_select')
            model = GridSearchCV(model, {axis: [2, 3]}, cv=3, scoring='accuracy')
        convert = [np.asarray, csr_matrix, csc_matrix][c['storage']]
        fit_params = {}
        if c['weighted']:
            fit_params['sample_weight'] = c['w']
        if c['score_weighted']:
            fit_params['cv_sample_weight'] = c['sw']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always'); phase = 'fit'
            with sklearn.config_context(enable_metadata_routing=bool(fit_params)):
                if c['operation']:
                    training = model.fit_transform(convert(c['x']), c['y'], **fit_params)
                else:
                    model.fit(convert(c['x']), c['y'], **fit_params)
            fitted = model.best_estimator_ if c['role'] >= 3 else model
            observed = fitted.named_steps['select'] if isinstance(fitted, Pipeline) else fitted
            prediction = fitted.predict(convert(c['z']))
            mapped = observed.transform(convert(c['z'])); phase = 'score'
            if c['score']:
                with sklearn.config_context(enable_metadata_routing=False):
                    score = observed.score(convert(c['z']), c['truth'])
            expected = dict(count=int(observed.n_features_), support=observed.support_.astype(int).tolist(),
                            ranking=observed.ranking_.tolist(), prediction=prediction.tolist(), transformed=mapped.toarray().tolist() if hasattr(mapped, 'toarray') else mapped.tolist())
            if c['score']: expected['score'] = float(score)
            if c['public_weighted']:
                phase = 'weighted_score'
                with sklearn.config_context(enable_metadata_routing=True):
                    observed.estimator.set_score_request(sample_weight=True)
                    observed.estimator_.set_score_request(sample_weight=True)
                    if c['cv']:
                        if c['callback']:
                            request = MetadataRequest(owner='matrix_callback'); request.score.add_request(param='sample_weight', alias=True)
                        elif observed.scoring is not None:
                            observed.scoring.set_score_request(sample_weight=True)
                    expected['weighted_score'] = float(observed.score(convert(c['z']), c['truth'], sample_weight=c['qw']))
            expected.update(counts=[], mean=[], std=[], splits=[])
            if c['cv']:
                cv = observed.cv_results_; nfold = len(c['folds']) if c['folds'] is not None else 3
                expected.update(counts=cv['n_features'].tolist(), mean=cv['mean_test_score'].tolist(), std=cv['std_test_score'].tolist(),
                                splits=np.column_stack([cv[f'split{i}_test_score'] for i in range(nfold)]).tolist())
            if c['operation']:
                expected['training'] = training.toarray().tolist() if hasattr(training, 'toarray') else training.tolist()
            if c['role']:
                with sklearn.config_context(enable_metadata_routing=False):
                    expected['delegated_score'] = float((model if c['role'] >= 3 else fitted).score(convert(c['z']), c['truth']))
            if c['role'] >= 3:
                expected.update(best_index=int(model.best_index_)+1, best_score=float(model.best_score_),
                                search_mean=model.cv_results_['mean_test_score'].tolist(), search_rank=model.cv_results_['rank_test_score'].tolist())
            if c['response_kind']:
                phase = 'response'
                raw = observed.predict_proba(convert(c['z'])) if c['response_kind'] == 1 else observed.decision_function(convert(c['z']))
                expected['classes'] = [a.tolist() for a in observed.classes_] if isinstance(observed.classes_, list) else observed.classes_.tolist()
                expected['response'] = [a.tolist() for a in raw] if isinstance(raw, list) else raw.tolist()
                response_list = isinstance(raw, list)
                response_rank = None if response_list else int(raw.ndim)
                if c['response_kind'] == 1:
                    raw_log = observed.predict_log_proba(convert(c['z']))
                    expected['log_response'] = [a.tolist() for a in raw_log] if isinstance(raw_log, list) else raw_log.tolist()
            messages = [str(w.message) for w in caught]
        return dict(accepted=True, raw_reference=expected, source_prediction_rank=int(prediction.ndim), response_list=response_list if c['response_kind'] else None, response_rank=response_rank if c['response_kind'] else None, source_warnings=messages)
    except Exception as error:
        if 'caught' in locals():
            messages = [str(w.message) for w in caught]
        return dict(accepted=False, raw_rejection=dict(type=type(error).__name__, message=str(error), phase=phase), source_warnings=messages)

def write_input(c, path):
    with path.open('w') as f:
        n, p = c['x'].shape; m, k = c['truth'].shape
        f.write(f"{n} {p} {m} {k} {c['kind']} {c['storage']} {c['cv']} {c['weighted']} {c['score_weighted']} {c['role']} {c['operation']} {c['callback']} {len(c['folds']) if c['folds'] is not None else -1} {c['public_weighted']} {c['score']} {c['response_kind']}\n{c['scoring']}\n")
        for a in [c['w'][None, :], c['sw'][None, :], c['qw'][None, :], c['x'], c['y'], c['z'], c['truth']]:
            np.savetxt(f, a, fmt='%.17g')
        for train, test in c['folds'] or []:
            f.write(f'{len(train)} {len(test)}\n')
            if len(train): np.savetxt(f, (train+1)[None, :], fmt='%d')
            if len(test): np.savetxt(f, (test+1)[None, :], fmt='%d')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path); ap.add_argument('--source-only', action='store_true')
    ap.add_argument('--results-dir', type=Path, required=True); ap.add_argument('--reference-cache', type=Path)
    args = ap.parse_args(); assert args.source_only or args.executable; assert sklearn.__version__ == '1.6.1'
    out = args.results_dir.resolve(); out.mkdir(parents=True, exist_ok=True); cases = fixtures()
    source_paths = {Path(inspect.getfile(type(base_model(i)))).resolve() for i in range(3)}
    source_paths.update(Path(m.__file__).resolve() for m in [rfe_source, metric_source, scorer_source])
    source_hashes = {str(p):sha(p) for p in sorted(source_paths)}
    report = dict(status='running', sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, source_hashes=source_hashes,
                  generator_sha256=sha(__file__), driver_sha256=sha(ROOT/'app/reference_recursive_class_matrix_driver.f90'), source_calls=0,
                  cases=[], matching_rejections=[], failures=[], one_response_adapter='Source vectors retained; native one-column arrays compared without changing Source values')
    cached = json.loads(args.reference_cache.read_text()) if args.reference_cache else None
    if cached:
        assert cached['source_hashes'] == source_hashes and cached['generator_sha256'] == sha(__file__)
        assert cached['driver_sha256'] == report['driver_sha256']
        assert [c['case'] for c in cached['cases']] == [c['case'] for c in cases]
    if args.executable: report['executable_sha256'] = sha(args.executable)
    def save(): (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    for index, c in enumerate(cases):
        key = c['case']; data = out/(key+'.txt'); actual_file = out/(key+'_actual.txt'); write_input(c, data)
        if cached:
            reference = cached['cases'][index]; assert reference['input_sha256'] == sha(data), 'cache input mismatch'
            reference = {k:v for k, v in reference.items() if k in ['accepted', 'raw_reference', 'raw_rejection', 'source_prediction_rank', 'source_warnings', 'response_list', 'response_rank']}
        else:
            reference = source_case(c); report['source_calls'] += 1
        record = dict(case=key, input_sha256=sha(data), **reference)
        if not args.source_only:
            run = subprocess.run([str(args.executable.resolve()), str(data), str(actual_file)], capture_output=True, text=True)
            record['returncode'] = run.returncode
            if not reference['accepted']:
                text = run.stdout+run.stderr; (out/(key+'_rejection.txt')).write_text(text)
                if run.returncode and 'fscikit-learn:' in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text:
                    report['matching_rejections'].append(key)
                else: report['failures'].append(dict(case=key, error='Source rejection did not match a controlled native rejection'))
            elif run.returncode:
                (out/(key+'_error.txt')).write_text(run.stdout+run.stderr); report['failures'].append(dict(case=key, error='Source accepted; native execution failed'))
            else:
                lines = iter(actual_file.read_text().splitlines()); row = lambda: np.fromstring(next(lines), sep=' ')
                matrix = lambda n: np.array([row() for _ in range(n)])
                actual = dict(count=int(next(lines)), support=row().astype(int), ranking=row().astype(int),
                              prediction=matrix(len(c['z'])), transformed=matrix(len(c['z'])))
                if c['score']: actual['score'] = float(next(lines))
                record['native_prediction_shape'] = list(actual['prediction'].shape)
                if 'weighted_score' in reference['raw_reference']: actual['weighted_score'] = float(next(lines))
                stages = int(next(lines)); actual.update(counts=row().astype(int), mean=row(), std=row(), splits=matrix(stages) if stages else [])
                if c['operation']: actual['training'] = matrix(len(c['x']))
                if c['role']: actual['delegated_score'] = float(next(lines))
                if c['role'] >= 3: actual.update(best_index=int(next(lines)), best_score=float(next(lines)), search_mean=row(), search_rank=row().astype(int))
                if c['response_kind']:
                    list_flag, count = map(int, next(lines).split()); values=[]; logs=[]; classes=[]
                    for j in range(count):
                        classes.append(row().astype(int)); width=int(next(lines)); values.append(matrix(len(c['z'])))
                        assert values[-1].shape[1] == width
                        if c['response_kind'] == 1: logs.append(matrix(len(c['z'])))
                    assert bool(list_flag) == reference['response_list']
                    actual['classes'] = classes if list_flag else classes[0]
                    actual['response'] = values if list_flag else values[0]
                    if c['response_kind'] == 1: actual['log_response'] = logs if list_flag else logs[0]
                assert list(lines) == [], key; record['actual_sha256'] = sha(actual_file)
                for field, wanted in reference['raw_reference'].items():
                    observed = actual[field]
                    if field == 'prediction' and reference['source_prediction_rank'] == 1:
                        assert c['y'].shape[1] == 1
                        observed = observed[:, 0]
                    if field == 'response' and not reference['response_list'] and reference['response_rank'] == 1:
                        observed = observed[:, 0]
                    try:
                        if field in ['response', 'log_response', 'classes'] and reference['response_list']:
                            assert len(observed) == len(wanted)
                            for a,b in zip(observed,wanted):
                                if field == 'classes': np.testing.assert_array_equal(a,b)
                                else: np.testing.assert_allclose(a,b,atol=4.e-7,rtol=4.e-7,equal_nan=True)
                        elif field in ['count', 'support', 'ranking', 'counts', 'best_index', 'search_rank', 'classes']:
                            np.testing.assert_array_equal(observed, wanted)
                        else: np.testing.assert_allclose(observed, wanted, atol=4.e-7, rtol=4.e-7, equal_nan=True)
                    except AssertionError as error: report['failures'].append(dict(case=key, field=field, error=str(error)))
        (out/(key+'_source.json')).write_text(json.dumps(reference, indent=2)+'\n')
        report['cases'].append(record)
        if len(report['cases']) % 50 == 0: save()
        if len(report['cases']) % 50 == 0: print(f"{len(report['cases'])}/{len(cases)} cases; {len(report['failures'])} differences", flush=True)
    report['status'] = 'source_generated' if args.source_only else ('failed' if report['failures'] else 'passed'); save()
    print(f"{len(cases)} cases; {len(report['matching_rejections'])} matching rejections; {len(report['failures'])} differences", flush=True)
    if report['failures']: raise SystemExit(1)

if __name__ == '__main__': main()
