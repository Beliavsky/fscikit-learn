"""Record sklearn 1.6.1 sparse chain augmentation before porting its dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.linear_model import SGDRegressor
from sklearn.naive_bayes import BernoulliNB
from sklearn.multioutput import RegressorChain, ClassifierChain
from compare_sparse_multioutput import feature_input

RECORDS = []


def describe(x, operation):
    assert sparse.issparse(x), (operation, type(x))
    matrix = x.tocsr(copy=True)
    original = matrix[:, :3]
    RECORDS.append(dict(operation=operation, format=x.format, shape=list(x.shape), source_nnz=int(x.nnz),
                        nnz=matrix.nnz, canonical=bool(matrix.has_canonical_format),
                        original_nnz=original.nnz, original_canonical=bool(original.has_canonical_format),
                        explicit_zeros=int(np.count_nonzero(matrix.data == 0))))


class RecordingRegressor(SGDRegressor):
    def fit(self, x, y, **kwargs):
        describe(x, 'fit')
        return super().fit(x, y, **kwargs)

    def predict(self, x):
        describe(x, 'predict')
        return super().predict(x)


class RecordingClassifier(BernoulliNB):
    def fit(self, x, y, **kwargs):
        describe(x, 'fit')
        return super().fit(x, y, **kwargs)

    def predict(self, x):
        describe(x, 'predict')
        return super().predict(x)

    def predict_proba(self, x):
        describe(x, 'predict_proba')
        return super().predict_proba(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    rng = np.random.default_rng(20261202)
    x = rng.integers(0, 4, (24, 3)).astype(float)
    query = rng.integers(0, 4, (7, 3)).astype(float)
    regression = x @ rng.normal(size=(3, 3)) + rng.normal(size=(24, 3))*.03
    classification = np.column_stack([(np.arange(24)+j) % 2 for j in range(3)])
    workflows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for classifier in [False, True]:
            for layout in [0, 1]:
                for cv in [None, 3]:
                    for order in [None, [2, 0, 1], 'random']:
                        matrix = feature_input(x, dict(sparse_layout=layout))
                        queries = feature_input(query, dict(sparse_layout=layout))
                        saved = [(a.copy(), b.copy()) for a, b in zip(
                            [matrix.data, matrix.indices, matrix.indptr],
                            [queries.data, queries.indices, queries.indptr])]
                        RECORDS.clear()
                        if classifier:
                            base = RecordingClassifier(alpha=.4)
                            model = ClassifierChain(base, order=order, cv=cv, random_state=7,
                                                    chain_method='predict_proba')
                            model.fit(matrix, classification)
                        else:
                            base = RecordingRegressor(max_iter=3, tol=None, shuffle=False,
                                                      learning_rate='constant', eta0=.02)
                            model = RegressorChain(base, order=order, cv=cv, random_state=7)
                            model.fit(matrix, regression)
                        prediction = model.predict(queries)
                        assert np.isfinite(prediction).all()
                        if classifier:
                            assert np.isfinite(model.predict_proba(queries)).all()
                        for (expected_x, expected_q), actual_x, actual_q in zip(saved,
                            [matrix.data, matrix.indices, matrix.indptr],
                            [queries.data, queries.indices, queries.indptr]):
                            np.testing.assert_array_equal(actual_x, expected_x)
                            np.testing.assert_array_equal(actual_q, expected_q)
                        fit = [row for row in RECORDS if row['operation'] == 'fit']
                        assert fit and all(row['original_canonical'] for row in fit)
                        assert len(fit) == (3 if cv is None else 9)
                        workflows.append(dict(classifier=classifier, layout=layout, cv=cv,
                                              order=order, fitted_order=np.asarray(model.order_).tolist(),
                                              records=list(RECORDS), input_preserved=True))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source = Path(sklearn.__file__).parent/'multioutput.py'
    result = dict(verified=True, sklearn=sklearn.__version__, scipy=scipy.__version__,
                  source_sha256=sha(source), probe_sha256=sha(__file__), workflows=workflows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(len(workflows), 'source sparse-chain storage workflows passed')


if __name__ == '__main__':
    main()
