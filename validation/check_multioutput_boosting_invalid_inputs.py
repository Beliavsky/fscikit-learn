"""Matched boosting multioutput/chain limitations and validation layers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import sklearn
from sklearn.ensemble import (HistGradientBoostingRegressor, HistGradientBoostingClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier, RegressorChain, ClassifierChain

CASES = dict(hist_reg_partial='regressor base has no native partial_fit',
             classic_reg_partial='regressor base has no native partial_fit',
             hist_clf_partial='classifier base has no native partial_fit',
             classic_clf_partial='classifier base has no native partial_fit')
CASES.update({name:'X contains NaN or infinity' for name in ['hist_rchain_nan', 'hist_cchain_nan',
    'hist_rchain_inf_query', 'hist_cchain_inf_query', 'classic_reg_nan', 'classic_clf_nan', 'reg_target_nan']})
CASES.update(hist_reg_weight='weight count mismatch', hist_clf_weight='weight count mismatch',
             hist_monotonic_chain='monotonic constraint width mismatch', hist_mask_chain='categorical mask width mismatch',
             hist_log_chain='classification chain base lacks requested response method',
             hist_cv_probability_missing='CV probability width differs from fitted classes',
             hist_cv_decision_missing='CV decision classes are incomplete',
             hist_category_inf='categorical values must be finite or NaN',
             classic_single_class='at least two classes')


def source(case):
    rows = np.arange(1, 25)
    x = np.column_stack([np.sin(rows), np.cos(rows), rows % 3, rows/24])
    y = np.column_stack([x[:, 0]+x[:, 1], 2*x[:, 0]-x[:, 1]])
    cy = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    hr = HistGradientBoostingRegressor(max_iter=2, min_samples_leaf=3, early_stopping=False)
    hc = HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=3, early_stopping=False)
    gr = GradientBoostingRegressor(n_estimators=2, max_depth=1)
    gc = GradientBoostingClassifier(n_estimators=2, max_depth=1)
    if case.endswith('partial'):
        reg = '_reg_' in case
        model = hr if case.startswith('hist') and reg else hc if case.startswith('hist') else gr if reg else gc
        return (MultiOutputRegressor if reg else MultiOutputClassifier)(model).partial_fit(x, y if reg else cy)
    if case == 'hist_rchain_nan':
        x[0, 0] = np.nan
        return RegressorChain(hr).fit(x, y)
    if case == 'hist_cchain_nan':
        x[0, 0] = np.nan
        return ClassifierChain(hc).fit(x, cy)
    if case == 'hist_rchain_inf_query':
        model = RegressorChain(hr).fit(x, y)
        x[0, 0] = np.inf
        return model.predict(x)
    if case == 'hist_cchain_inf_query':
        model = ClassifierChain(hc).fit(x, cy)
        x[0, 0] = np.inf
        return model.predict_proba(x)
    if case == 'classic_reg_nan':
        x[0, 0] = np.nan
        return MultiOutputRegressor(gr).fit(x, y)
    if case == 'classic_clf_nan':
        x[0, 0] = np.nan
        return MultiOutputClassifier(gc).fit(x, cy)
    if case == 'reg_target_nan':
        y[0, 0] = np.nan
        return MultiOutputRegressor(hr).fit(x, y)
    if case in ['hist_reg_weight', 'hist_clf_weight']:
        model = hr if case == 'hist_reg_weight' else hc
        model.set_fit_request(sample_weight=True)
        return (MultiOutputRegressor if case == 'hist_reg_weight' else MultiOutputClassifier)(model).fit(
            x, y if case == 'hist_reg_weight' else cy, sample_weight=np.ones(23))
    if case == 'hist_monotonic_chain':return RegressorChain(hr.set_params(monotonic_cst=[1, 0, 0, -1])).fit(x, y)
    if case == 'hist_mask_chain':return ClassifierChain(hc.set_params(categorical_features=[False, False, True, False])).fit(x, cy)
    if case == 'hist_log_chain':return ClassifierChain(hc, chain_method='predict_log_proba').fit(x, cy)
    if case.startswith('hist_cv_'):
        cy[:, 0] = 0
        cy[0, 0] = 1
        method = 'predict_proba' if 'probability' in case else 'decision_function'
        return ClassifierChain(hc, chain_method=method, cv=2).fit(x, cy)
    if case == 'hist_category_inf':
        model = MultiOutputClassifier(hc.set_params(categorical_features=[2])).fit(x, cy)
        x[0, 2] = np.inf
        return model.predict_proba(x)
    cy[:, 0] = 0
    return MultiOutputClassifier(gc).fit(x, cy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    sklearn.set_config(enable_metadata_routing=True)
    exe = args.executable.resolve()
    sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest = sha(exe)
    checks = []
    for case, expected in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:source(case)
            except (AttributeError, TypeError, ValueError) as error:source_error = type(error).__name__
            else:raise AssertionError(('Source did not reject', case))
        run = subprocess.run([str(exe), case], text=True, capture_output=True)
        output = run.stdout+run.stderr
        assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output)
        checks.append(dict(case=case, passed=True, expected=expected, source_error=source_error))
    assert sha(exe) == digest
    args.report.write_text(json.dumps(dict(profile=args.profile, checks=checks, executable_sha256=digest,
                                         validator_sha256=sha(__file__)), indent=2)+'\n')
    print(len(checks), 'matched multioutput/chain boosting rejections passed')


if __name__ == '__main__':main()
