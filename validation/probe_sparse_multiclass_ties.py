"""Record source dense/CSR ComplementNB tie differences; no native claim."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.multiclass import OneVsOneClassifier
from sklearn.naive_bayes import ComplementNB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    x = np.array([[i % 3, i % 4, i % 5] for i in range(1, 19)], dtype=float)
    y = np.array([-2, 5, 12])[np.arange(1, 19) % 3]
    weights = np.arange(1, 19) % 5 / 3
    sparse = csr_matrix(x)
    before = [a.tobytes() for a in [sparse.indptr, sparse.indices, sparse.data]]
    with config_context(enable_metadata_routing=True):
        def fit(data):
            base = ComplementNB(alpha=.4, norm=True).set_fit_request(sample_weight=True)
            return OneVsOneClassifier(base).fit(data, y, sample_weight=weights)
        dense_model, sparse_model = fit(x), fit(sparse)
    certificates = []
    for pair, (dense, csr) in enumerate(zip(dense_model.estimators_, sparse_model.estimators_)):
        np.testing.assert_allclose(dense.feature_log_prob_, csr.feature_log_prob_, atol=3e-15, rtol=3e-15)
        a, b = dense._joint_log_likelihood(x), csr._joint_log_likelihood(sparse)
        np.testing.assert_allclose(a, b, atol=3e-15, rtol=3e-15)
        for row in np.flatnonzero(dense.predict(x) != csr.predict(sparse)):
            bound = 64*np.finfo(float).eps*max(1., abs(a[row]).max(), abs(b[row]).max())
            gaps = [abs(np.diff(a[row])[0]), abs(np.diff(b[row])[0])]
            assert all(np.isfinite(gap) and gap <= bound for gap in gaps)
            certificates.append(dict(pair=pair, row=int(row), dense_gap=gaps[0], sparse_gap=gaps[1], bound=bound))
    assert certificates
    assert before == [a.tobytes() for a in [sparse.indptr, sparse.indices, sparse.data]]
    source = Path(sklearn.__file__).parent
    result = dict(reference_only=True, sklearn=sklearn.__version__, x=x.tolist(), y=y.tolist(),
        sample_weight=weights.tolist(), certificates=certificates,
        source_sha256={p:hashlib.sha256((source/p).read_bytes()).hexdigest()
            for p in ['multiclass.py', 'naive_bayes.py']},
        maximum_ovo_difference=float(np.max(abs(dense_model.decision_function(x)
            -sparse_model.decision_function(sparse)))))
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(len(certificates), 'source-only dense/CSR binary tie differences recorded')


if __name__ == '__main__':
    main()
