"""Sparse OVR/OVO regression bases against sklearn's CSR solver routes."""
from functools import partial
from sklearn.linear_model import Ridge
import compare_multiclass as oracle
from compare_sparse_multiclass import sparse_input

original_fixtures = oracle.fixtures


def fixtures(seed):
    for fixture in original_fixtures(seed):
        cfg, *rest = fixture
        if cfg['base'] not in [13, 14, 15]:
            continue
        if cfg['base'] == 14:
            # The dense suite uses SVD. sklearn's SVD Ridge rejects CSR;
            # auto selects the supported sparse solver, as the native base does.
            rest[-1] = Ridge(alpha=.7, solver='auto')
        for layout in [0, 1]:
            yield dict(cfg, sparse_layout=layout, seed=seed), *rest


if __name__ == '__main__':
    oracle.fixtures = fixtures
    oracle.feature_input = sparse_input
    oracle.resolve = partial(oracle.resolve, target='reference_sparse_multiclass_driver')
    oracle.main()
