"""Record sklearn weighted linear-regression multiclass contracts; source only."""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import sklearn
from sklearn import config_context
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from compare_sparse_multiclass import sparse_input


def storage(x):
    arrays = [x.indptr, x.indices, x.data] if hasattr(x, 'indptr') else [x]
    return [(a.dtype.str, a.shape, a.tobytes()) for a in arrays]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(373137)
    dense = rng.normal(size=(30, 3)); dense[rng.random(dense.shape) < .4] = 0
    labels = np.array([-3, 2, 9])[np.arange(30) % 3]
    checks = []
    for family in ['ols', 'ridge']:
        for layout in ['dense', 'canonical', 'raw']:
            x = dense.copy() if layout == 'dense' else sparse_input(dense,
                dict(sparse_layout=0 if layout == 'canonical' else 1))
            for mode in ['ovr', 'ovo']:
                for constant in [False, True]:
                    if constant and mode == 'ovo':
                        continue
                    y = np.full(30, 9) if constant else labels
                    for weighting in ['unit', 'nonuniform', 'zero', 'negative', 'nonfinite']:
                        w = np.ones(30) if weighting == 'unit' else .1+(np.arange(30) % 7)/5
                        if weighting == 'zero': w[:] = 0
                        if weighting == 'negative': w[0] = -1
                        if weighting == 'nonfinite': w[0] = np.nan
                        before = storage(x)
                        case = dict(family=family, layout=layout, mode=mode,
                            constant=constant, weighting=weighting)
                        with warnings.catch_warnings(), config_context(enable_metadata_routing=True):
                            warnings.simplefilter('ignore')
                            base = (LinearRegression() if family == 'ols' else
                                Ridge(alpha=.7, solver='auto')).set_fit_request(sample_weight=True)
                            model = OneVsRestClassifier(base) if mode == 'ovr' else OneVsOneClassifier(base)
                            stage = 'fit'
                            try:
                                model.fit(x, y, sample_weight=w)
                                stage = 'predict'; prediction = model.predict(x)
                                case.update(accepted=True, predicted_classes=np.unique(prediction).tolist(),
                                    score=float(model.score(x, y)),
                                    nonfinite_binary_responses=sum(int((~np.isfinite(head.predict(x))).sum())
                                        for head in model.estimators_))
                            except (ValueError, ZeroDivisionError, TypeError) as error:
                                case.update(accepted=False, stage=stage,
                                    source_error=type(error).__name__, diagnostic=str(error))
                        case['storage_preserved'] = storage(x) == before
                        assert case['storage_preserved']
                        checks.append(case)
    assert len(checks) == 90
    ordinary = [c for c in checks if not c['constant'] and c['weighting'] in ['unit', 'nonuniform']]
    assert len(ordinary) == 24 and all(c['accepted'] for c in ordinary)
    assert all(c['nonfinite_binary_responses'] == 0 for c in ordinary)
    source = Path(sklearn.__file__).parent
    result = dict(reference_only=True, sklearn=sklearn.__version__, cases=checks,
        source_sha256={p:hashlib.sha256((source/p).read_bytes()).hexdigest()
            for p in ['multiclass.py', 'linear_model/_base.py', 'linear_model/_ridge.py']})
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(len(checks), 'source-only weighted linear multiclass workflows recorded')
    print(sum(c['accepted'] for c in checks), 'accepted;', sum(not c['accepted'] for c in checks), 'rejected')


if __name__ == '__main__':
    main()
