"""Compare boosting calibration validation failures against installed sklearn."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier

CASES = dict(prefit_unfit='prefit calibration estimator is not fitted',
    classic_nan_fit='X contains NaN or infinity', classic_nan_query='X contains NaN or infinity',
    category_inf='categorical values must be finite or NaN',
    weight_length='calibration sample weight length mismatch', weight_nan='calibration sample weights must be finite',
    query_width='calibration feature count mismatch',
    single_cv_margin='single-class calibration CV margin output is not supported by source',
    classic_single='at least two classes')

def source(case):
    rows = np.arange(1, 25)
    x = np.column_stack([np.sin(rows), np.cos(rows), rows % 3])
    y = rows % 2
    hist = HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=3, early_stopping=False)
    classic = GradientBoostingClassifier(n_estimators=2)
    base = classic if case.startswith('classic') else hist
    if case == 'category_inf':
        hist.set_params(categorical_features=[2]);x[0, 2] = np.inf
    if case == 'classic_nan_fit':x[0, 0] = np.nan
    if case in ['classic_single', 'single_cv_margin']:y[:] = 0
    model = CalibratedClassifierCV(base, cv='prefit' if case == 'prefit_unfit' else 3,
                                  ensemble=case != 'single_cv_margin')
    w = np.ones(23 if case == 'weight_length' else 24)
    if case == 'weight_nan':w[0] = np.nan
    model.fit(x, y, sample_weight=w if case.startswith('weight') else None)
    if case == 'classic_nan_query':x[0, 0] = np.nan
    return model.predict_proba(x[:, :2] if case == 'query_width' else x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', required=True)
    args = ap.parse_args()
    results = []
    for case, diagnostic in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:source(case)
            except (ValueError, TypeError, AttributeError) as error:source_error = type(error).__name__
            else:raise AssertionError(('source accepted', case))
        run = subprocess.run([str(args.executable.resolve()), case], text=True, capture_output=True)
        output = run.stdout+run.stderr
        assert run.returncode != 0 and diagnostic in output, (case, output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output)
        results.append(dict(case=case, expected=diagnostic, source_error=source_error, passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True, profile=args.profile,
        sklearn=sklearn.__version__, checks=results,
        executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    print(len(results), 'matched boosting calibration input rejections passed')

if __name__ == '__main__':main()
