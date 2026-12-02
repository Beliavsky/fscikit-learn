"""Incremental PA multiclass reductions against installed sklearn 1.6.1."""
from sklearn.linear_model import PassiveAggressiveClassifier
import compare_multiclass as oracle

original_fixtures = oracle.fixtures


def fixtures(seed):
    for cfg, x, y, query, truth, w, sw, cuts, declared, _ in original_fixtures(seed):
        if cfg['base'] != 2 or cfg['weighted']:
            continue
        for loss in [0, 1]:
            for average in [0, 1, 3, 100]:
                settings = dict(cfg, base=9, loss=loss, average=average)
                estimator = PassiveAggressiveClassifier(C=.7, max_iter=4,
                    tol=None, shuffle=False, random_state=0,
                    loss='squared_hinge' if loss else 'hinge', average=average)
                yield settings, x, y, query, truth, w, sw, cuts, declared, estimator


if __name__ == '__main__':
    oracle.fixtures = fixtures
    oracle.main()
