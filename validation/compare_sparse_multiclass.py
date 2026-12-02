"""CSR reductions against sklearn, retaining raw duplicate/unsorted storage."""
import numpy as np
import copy
import warnings
from functools import partial
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.linear_model import Perceptron
from sklearn.multiclass import OutputCodeClassifier
import compare_multiclass as oracle
from compare_discrete_multiclass import fixtures as counts
from compare_pa_multiclass import fixtures as passive
from compare_svc_sparse import raw_gram

original_fixtures = oracle.fixtures


def expected_failure(cfg, x, y, query, truth, w, sw, cuts, declared, estimator, run):
    # CSR Bernoulli binarization retains duplicate stored positive entries.
    # Source may consequently produce nonfinite head probabilities and reject
    # output-code decoding. Certify that exact rejection, never a native crash.
    if cfg['mode'] != 2 or 'output-code responses must be finite' not in run.stdout:
        return None
    assert 'SIGFPE' not in run.stdout and 'Fortran runtime error' not in run.stdout
    x, query = sparse_input(x, cfg), sparse_input(query, cfg)
    stage = 'prototype'
    try:
        with warnings.catch_warnings(), config_context(enable_metadata_routing=cfg['weighted']):
            warnings.simplefilter('ignore')
            base = copy.deepcopy(estimator)
            if cfg['weighted']:
                base.set_fit_request(sample_weight=True)
            base.fit(x, np.arange(1, len(y)+1) % 2); base.predict(query)
            model = OutputCodeClassifier(base, code_size=cfg['code_size'], random_state=cfg['seed'])
            stage = 'fit'
            model.fit(x, y[:, 0], **(dict(sample_weight=w) if cfg['weighted'] else {}))
            stage = 'score'
            model.score(query, truth[:, 0])
    except ValueError as error:
        assert stage == 'score' and ('NaN' in str(error) or 'infinity' in str(error)), (stage, error)
        return dict(stage=stage, source_error=type(error).__name__, diagnostic=str(error),
            native_diagnostic='output-code responses must be finite')
    raise AssertionError(('native rejected an accepted source workflow', cfg))


def sparse_input(values, config):
    if config['sparse_layout'] == 0:
        return csr_matrix(values)
    n, p = values.shape
    columns = np.r_[np.repeat(np.arange(p-1, -1, -1), 2), 0]
    data = np.empty((n, 2*p+1))
    data[:, :-1:2] = values[:, ::-1]*.25
    data[:, 1:-1:2] = values[:, ::-1]*.75
    data[:, -1] = 0
    return csr_matrix((data.ravel(), np.tile(columns, n), np.arange(n+1)*(2*p+1)), shape=(n, p))


def dense_fixtures(seed):
    yield from counts(seed)
    yield from passive(seed)
    for fixture in original_fixtures(seed):
        if fixture[0]['base'] in [2, 11, 12]:
            yield fixture
        cfg, *rest = fixture
        if cfg['base'] == 2:
            rest[-1] = Perceptron(eta0=.1, max_iter=4, tol=None, shuffle=False, random_state=0)
            yield dict(cfg, base=8, average=0, loss=0), *rest


def fixtures(seed):
    for fixture in dense_fixtures(seed):
        cfg, *rest = fixture
        for layout in [0, 1]:
            yield dict(cfg, sparse_layout=layout, seed=seed), *rest


if __name__ == '__main__':
    oracle.resolve = partial(oracle.resolve, target='reference_sparse_multiclass_driver')
    oracle.feature_input = sparse_input
    oracle.native_failure = expected_failure
    oracle.training_kernel = lambda x: raw_gram(x, 'rbf', .4, 0., 3)
    oracle.fixtures = fixtures
    oracle.main()
