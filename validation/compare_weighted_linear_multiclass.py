"""Weighted direct OLS/Ridge multiclass fits with dense and CSR features."""
import argparse
from functools import partial
import sys
import numpy as np
from sklearn.linear_model import Ridge
import compare_multiclass as oracle
from compare_sparse_multiclass import sparse_input

original_fixtures = oracle.fixtures


def fixtures(seed, storage='dense'):
    for fixture in original_fixtures(seed):
        cfg, x, y, query, truth, w, sw, cuts, declared, estimator = fixture
        if cfg['base'] not in [13, 14]:
            continue
        layout = {'dense': -1, 'canonical': 0, 'raw': 1}[storage]
        if cfg['base'] == 14 and storage != 'dense':
            estimator = Ridge(alpha=.7, solver='auto')
        weights = .1+(np.arange(len(x)) % 7)/5
        weights[::7] = 0
        yield dict(cfg, weighted=True, sparse_layout=layout), x, y, query, truth, weights, sw, cuts, declared, estimator


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--storage', choices=['dense', 'canonical', 'raw'], default='dense')
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    oracle.fixtures = partial(fixtures, storage=args.storage)
    oracle.feature_input = lambda values, cfg: values if cfg['sparse_layout'] < 0 else sparse_input(values, cfg)
    if args.storage != 'dense':
        oracle.resolve = partial(oracle.resolve, target='reference_sparse_multiclass_driver')
    oracle.main()
