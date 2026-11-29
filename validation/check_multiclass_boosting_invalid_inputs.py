"""Boosting multiclass capability and child-validation rejections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from sklearn import config_context
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier

CASES = {name:'multiclass base has no native partial_fit' for name in
         ['hist_ovr_partial', 'hist_ovo_partial', 'classic_ovr_partial', 'classic_ovo_partial',
          'hist_reg_partial', 'classic_reg_partial']}
CASES.update({name:'output-code base requires decision_function or predict_proba' for name in
              ['hist_reg_ecoc', 'classic_reg_ecoc']})
CASES.update({name:'multiclass base lacks predict_proba' for name in ['hist_reg_proba', 'classic_reg_proba']})
CASES.update({name:'multiclass base lacks decision_function' for name in ['hist_reg_decision', 'classic_reg_decision']})
CASES.update(classic_nan_fit='X contains NaN or infinity', classic_inf_predict='X contains NaN or infinity',
             hist_category_inf_fit='categorical values must be finite or NaN',
             hist_category_inf_query='categorical values must be finite or NaN',
             hist_query_columns='multiclass feature count mismatch', hist_weight_length='sample weight length mismatch',
             classic_weight_nan='sample weights must be finite')


def source(case):
    n = 24
    rows = np.arange(1, n+1)
    x = np.column_stack([np.sin(rows), np.cos(rows), rows % 3, rows/n])
    y = np.arange(n) % 3
    hist = case.startswith('hist')
    reg = '_reg_' in case
    if hist:
        base = (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(
            max_iter=2, min_samples_leaf=3, early_stopping=False)
    else:
        base = (GradientBoostingRegressor if reg else GradientBoostingClassifier)(n_estimators=2, max_depth=1)
    if 'category' in case:base.set_params(categorical_features=[2])
    if 'partial' in case:
        model = (OneVsOneClassifier if '_ovo_' in case else OneVsRestClassifier)(base)
        return model.partial_fit(x, y, classes=[0, 1, 2])
    if 'ecoc' in case:return OutputCodeClassifier(base).fit(x, y)
    if case in ['hist_reg_proba', 'classic_reg_proba']:
        return OneVsRestClassifier(base).fit(x, y).predict_proba(x)
    if case in ['hist_reg_decision', 'classic_reg_decision']:
        return OneVsRestClassifier(base).fit(x, y).decision_function(x)
    if case == 'classic_nan_fit':
        x[0, 0] = np.nan
        return OneVsRestClassifier(base).fit(x, y)
    if case == 'classic_inf_predict':
        model = OneVsOneClassifier(base).fit(x, y)
        x[0, 0] = np.inf
        return model.decision_function(x)
    if case == 'hist_category_inf_fit':
        x[0, 2] = np.inf
        return OneVsRestClassifier(base).fit(x, y)
    if case == 'hist_category_inf_query':
        model = OneVsRestClassifier(base).fit(x, y)
        x[0, 2] = np.inf
        return model.predict_proba(x)
    if case == 'hist_query_columns':return OneVsRestClassifier(base).fit(x, y).predict_proba(x[:, :3])
    base.set_fit_request(sample_weight=True)
    if case == 'hist_weight_length':return OneVsRestClassifier(base).fit(x, y, sample_weight=np.ones(n-1))
    weights = np.ones(n)
    weights[0] = np.nan
    return OutputCodeClassifier(base).fit(x, y, sample_weight=weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    exe = args.executable.resolve()
    sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest = sha(exe)
    checks = []
    with config_context(enable_metadata_routing=True):
        for case, expected in CASES.items():
            try:source(case)
            except (AttributeError, ValueError, TypeError) as error:source_error = type(error).__name__
            else:raise AssertionError(('Source did not reject', case))
            run = subprocess.run([str(exe), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output)
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output)
            checks.append(dict(case=case, passed=True, expected=expected, source_error=source_error))
    assert sha(exe) == digest
    args.report.write_text(json.dumps(dict(profile=args.profile, checks=checks,
                            executable_sha256=digest, validator_sha256=sha(__file__)), indent=2)+'\n')
    print(len(checks), 'matched boosting multiclass rejections passed')


if __name__ == '__main__':main()
