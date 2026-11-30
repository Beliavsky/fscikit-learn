"""Record sklearn 1.6.1 sparse reduction behavior before native integration.

This is a Python reference probe; it does not claim native sparse support.
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn import config_context
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier, OutputCodeClassifier
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB


def probe():
    rng = np.random.default_rng(306286)
    n, p = 30, 3
    dense = rng.uniform(0, 2, (n, p))
    dense[rng.random((n, p)) < .65] = 0
    canonical = csr_matrix(dense)
    raw = csr_matrix((np.tile([.2, .3, .4, 0.], n),
        np.tile([2, 0, 2, 1], n), np.arange(0, 4*n+1, 4)), shape=(n, p))
    nonfinite = canonical.copy()
    nonfinite.data[0] = np.nan
    checks = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for family in ['multinomial', 'bernoulli', 'complement']:
            for reduction in ['ovr', 'ovo', 'code']:
                for layout, original in [('canonical', canonical), ('raw_duplicates', raw), ('nan', nonfinite)]:
                    for constant in [False, True]:
                        y = np.full(n, -3) if constant else np.array([-3, 2, 9])[np.arange(n) % 3]
                        for weighted in [False, True]:
                            for streaming in ([False] if reduction == 'code' else [False, True]):
                                x = original.copy()
                                before = [a.copy() for a in (x.indptr, x.indices, x.data)]
                                base = (MultinomialNB(alpha=.4) if family == 'multinomial' else
                                    BernoulliNB(alpha=.4) if family == 'bernoulli' else
                                    ComplementNB(alpha=.4, norm=True))
                                weights = .1+(np.arange(n) % 7)/5
                                weights[::7] = 0
                                case = dict(family=family, reduction=reduction, layout=layout,
                                    constant=constant, weighted=weighted, streaming=streaming)
                                stage = 'fit'
                                with config_context(enable_metadata_routing=weighted):
                                    if weighted:
                                        base.set_fit_request(sample_weight=True)
                                        if streaming:
                                            base.set_partial_fit_request(sample_weight=True)
                                    model = (OneVsRestClassifier(base) if reduction == 'ovr' else
                                        OneVsOneClassifier(base) if reduction == 'ovo' else
                                        OutputCodeClassifier(base, code_size=2, random_state=37))
                                    try:
                                        if streaming:
                                            for first, last in [(0, 10), (10, n)]:
                                                kwargs = dict(sample_weight=weights[first:last]) if weighted else {}
                                                model.partial_fit(x[first:last], y[first:last], classes=[-3, 2, 9], **kwargs)
                                        else:
                                            model.fit(x, y, **(dict(sample_weight=weights) if weighted else {}))
                                        case['fit_accepted'] = True
                                        stage = 'predict'
                                        prediction = model.predict(x)
                                        case['predict_accepted'] = True
                                        case['predicted_classes'] = np.unique(prediction).tolist()
                                        if hasattr(model, 'predict_proba'):
                                            stage = 'predict_proba'
                                            proba = model.predict_proba(x)
                                            case['probability_shape'] = list(proba.shape)
                                            case['nonfinite_probabilities'] = int((~np.isfinite(proba)).sum())
                                    except (ValueError, TypeError, AttributeError, IndexError) as error:
                                        case['failure_stage'] = stage
                                        case['source_error'] = type(error).__name__
                                        case['diagnostic'] = str(error)
                                case['input_arrays_preserved'] = all(
                                    a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                                    for a, b in zip(before, (x.indptr, x.indices, x.data)))
                                checks.append(case)
    assert len(checks) == 180
    # Constant fits bypass NB's feature-value checks, including CSR NaNs.
    constants = [c for c in checks if c['constant'] and c['layout'] == 'nan'
        and not c['streaming'] and c['reduction'] in ['ovr', 'code']]
    assert len(constants) == 12 and all(c.get('predict_accepted') for c in constants)
    ordinary = [c for c in checks if not c['constant'] and c['layout'] == 'nan']
    assert all(c.get('failure_stage') == 'fit' for c in ordinary)
    assert all(c['input_arrays_preserved'] for c in checks)
    source = Path(sklearn.__file__).parent
    return dict(sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
        reference_only=True, native_sparse_reductions_pending=True,
        source_sha256={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
            for name in ['multiclass.py', 'naive_bayes.py', 'utils/_indexing.py']}, checks=checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    result = probe()
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    failures = sum('failure_stage' in case for case in result['checks'])
    print(len(result['checks']), 'sparse reference workflows recorded;', failures, 'expected source failures')


if __name__ == '__main__':
    main()
