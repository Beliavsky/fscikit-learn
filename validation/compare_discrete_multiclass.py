"""Weighted and streaming discrete NB multiclass reductions, sklearn 1.6.1."""
import numpy as np
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB
import compare_multiclass as oracle
from compare_categorical_multiclass import fixtures as categorical_fixtures


def fixtures(seed):
    for base in [5, 6, 7]:
        for cfg, x, y, query, truth, w, sw, cuts, declared, _ in categorical_fixtures(seed):
            cfg = dict(cfg, base=base)
            if cfg['mode'] == 2:
                cfg['weighted'] = True
                w = .1+(np.arange(len(x)) % 11)/7
                w[::7] = 0
            case = cfg['case']
            config = {11: 1, 12: 2, 13: 3, 16: 4, 17: 7,
                18: 1, 19: 2, 20: 4, 21: 3, 22: 2, 23: 4}.get(case, 0)
            if base == 6 and config == 4:
                config = 5
            if base == 7 and case in [17, 23]:
                config = 6
            cfg['average'] = config
            # Count models require nonnegative data. Raw Bernoulli tests also
            # retain fractional counts instead of accidentally testing binarized data.
            x = np.maximum(x, 0)
            query = np.maximum(query, 0)
            if base == 6 and config == 5:
                x = x / 5; query = query / 5
            alpha = np.array([.2, .4, .7]) if config == 4 else 1e-12 if config in [3, 7] else .4
            kwargs = dict(alpha=alpha, force_alpha=config != 3, fit_prior=config != 1,
                class_prior=[.3, .7] if config == 2 else None)
            estimator = (MultinomialNB(**kwargs) if base == 5 else
                BernoulliNB(binarize=None if config == 5 else 0, **kwargs) if base == 6 else
                ComplementNB(norm=config != 6, **kwargs))
            yield cfg, x, y, query, truth, w, sw, cuts, declared, estimator


if __name__ == '__main__':
    oracle.fixtures = fixtures
    oracle.main()
