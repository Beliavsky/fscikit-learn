"""Categorical multiclass reductions using the retained full-state oracle."""
import sys
import numpy as np
from sklearn.naive_bayes import CategoricalNB
import compare_multiclass as oracle


def fixtures(seed):
    rng = np.random.default_rng(seed)
    for mode in range(3):
        for case in range(24):
            if mode == 1 and case == 3:
                continue
            if mode == 2 and case in [4, 5, 6, 7, 8, 9, 10, 14, 15, 18, 19, 20, 21, 22, 23]:
                continue
            n, p, m = 54, 3, 9
            k = 2 if case == 1 else 4 if case == 2 else 1 if case == 3 else 3
            labels = np.array([-9, 4, 23, 71])[:k]
            x = rng.integers(0, 5, size=(n, p)).astype(float)
            query = rng.integers(0, 5, size=(m, p)).astype(float)
            # Exercise conversion before negativity checks and reserved categories.
            x += rng.uniform(0, .9, x.shape)
            query += rng.uniform(0, .9, query.shape)
            x[x < 1] -= .95
            query[query < 1] -= .95
            y = labels[(np.arange(n)+k-1) % k, None]
            truth = labels[np.arange(m) % k, None]
            kind = int(mode == 0 and case in [4, 5, 14, 15])
            if kind:
                y = rng.integers(0, 2, (n, 3))
                truth = rng.integers(0, 2, (m, 3))
                y[0] = 0; y[1] = 1
                if case == 5:
                    y[:, 0] = 0; truth[:, 0] = 0
            weighted = case in [7, 9, 10, 15, 18, 19, 20, 21, 22, 23]
            w = rng.uniform(.1, 2, n) if weighted else np.ones(n)
            if weighted:
                w[::7] = 0
            if case == 10:
                w[:] = 0
            sw = rng.uniform(.1, 2, m)
            cuts = [1, 6, 22, n] if case in [6, 7, 18, 19, 20] else [14, 29, n] if case in [8, 9, 14, 15, 21, 22, 23] else []
            initial = case in [8, 9, 14, 15, 21, 22, 23]
            declared = np.arange(3) if kind else np.r_[labels, 100] if cuts and not initial else labels
            declared = np.r_[declared[::-1], declared[0]]
            config = {11: 1, 12: 2, 13: 3, 16: 4, 17: 5,
                18: 3, 19: 4, 20: 5, 21: 2, 22: 4, 23: 5}.get(case, 0)
            estimator = CategoricalNB(alpha=0 if config in [1, 2] else .4,
                force_alpha=config != 2, fit_prior=config != 3,
                class_prior=[.3, .7] if config == 4 else None,
                min_categories=[8, 9, 10] if config == 5 else 8)
            yield dict(seed=seed, mode=mode, base=19, case=case, kind=kind,
                average=config, loss=0, weighted=weighted, initial_fit=initial,
                refit=bool(cuts), code_size=2.25), x, y, query, truth, w, sw, cuts, declared, estimator


if __name__ == '__main__':
    oracle.fixtures = fixtures
    oracle.main()
