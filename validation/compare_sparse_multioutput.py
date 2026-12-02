"""Independent-output wrappers against genuine SciPy CSR sklearn inputs."""
from functools import partial
import copy
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge, PassiveAggressiveRegressor, PassiveAggressiveClassifier, Perceptron
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB
import compare_multioutput as oracle


dense_fixtures = oracle.fixtures


def fixtures(seed):
    for values in dense_fixtures(seed):
        x, y, query, qy, weights, score_weights, cuts, estimator, cfg = values
        if cfg['mode'] == 0 and cfg['base'] not in [0, 1, 3]:
            continue
        if cfg['mode'] == 1 and cfg['base'] not in [2, 5, 6, 7]:
            continue
        if isinstance(estimator, Ridge):
            estimator = Ridge(alpha=.7, solver='auto', tol=1.e-12)
        for layout in [0, 1]:
            yield x, y, query, qy, weights, score_weights, cuts, copy.deepcopy(estimator), dict(cfg, sparse_layout=layout)
    # Exercise each additional native sparse family through the same streaming,
    # clone, target-shrink and refit protocol as the SGD reference fixtures.
    for values in dense_fixtures(seed):
        x, y, query, qy, weights, score_weights, cuts, estimator, cfg = values
        mode, base = cfg['mode'], cfg['base']
        families = []
        if mode == 0 and base == 3:
            if not cuts:
                from sklearn.linear_model import LinearRegression
                families += [(0, LinearRegression(), cfg), (1, Ridge(alpha=.7, tol=1.e-12), cfg)]
            if not cfg['weighted']:
                families += [(6, MLPRegressor(hidden_layer_sizes=(4,), max_iter=3, shuffle=False, random_state=0), cfg),
                    (7, PassiveAggressiveRegressor(max_iter=4, tol=None, shuffle=False,
                        average=cfg['average'], fit_intercept=cfg['intercept'], random_state=0), cfg)]
        if mode == 1 and base == 2:
            families.append((8, Perceptron(max_iter=4, tol=None, shuffle=False,
                fit_intercept=cfg['intercept'], random_state=0), dict(cfg, probability=False)))
            if not cfg['weighted']:
                families += [(9, PassiveAggressiveClassifier(max_iter=4, tol=None, shuffle=False,
                    average=cfg['average'], fit_intercept=cfg['intercept'], random_state=0), dict(cfg, probability=False)),
                    (10, MLPClassifier(hidden_layer_sizes=(4,), max_iter=3, shuffle=False, random_state=0),
                        dict(cfg, probability=True))]
            if cuts:
                for nb_base, nb in [(5, MultinomialNB(alpha=.4)), (6, BernoulliNB(alpha=.4)),
                                    (7, ComplementNB(alpha=.4, norm=True))]:
                    families.append((nb_base, nb, dict(cfg, probability=True)))
        for new_base, new_estimator, new_cfg in families:
            input_x, input_query = x, query
            if mode == 1 and new_base in [5, 6, 7]:
                input_x, input_query = np.abs(x), np.abs(query)
            for layout in [0, 1]:
                yield input_x, y, input_query, qy, weights, score_weights, cuts, copy.deepcopy(new_estimator), dict(
                    new_cfg, base=new_base, sparse_layout=layout)


def feature_input(values, cfg):
    if cfg['sparse_layout'] == 0:
        matrix = csr_matrix(values)
    else:
        n, p = values.shape
        indices = np.tile(np.r_[np.repeat(np.arange(p-1, -1, -1), 2), 0], n)
        data = np.zeros((n, 2*p+1))
        data[:, :2*p:2] = values[:, ::-1]*.25
        data[:, 1:2*p:2] = values[:, ::-1]*.75
        matrix = csr_matrix((data.ravel(), indices, np.arange(n+1)*(2*p+1)), shape=values.shape)
    matrix._reference_storage = [a.copy() for a in [matrix.data, matrix.indices, matrix.indptr]]
    return matrix


def check_feature_input(matrix, cfg):
    for actual, original in zip([matrix.data, matrix.indices, matrix.indptr], matrix._reference_storage):
        np.testing.assert_array_equal(actual, original)


if __name__ == '__main__':
    oracle.fixtures = fixtures
    oracle.feature_input = feature_input
    oracle.check_feature_input = check_feature_input
    oracle.resolve = partial(oracle.resolve, target='reference_sparse_multioutput_driver')
    oracle.main()
