"""Explain signed-class-mass trajectories and inspect actual solver status.

The controls audit infers convergence from warnings. Newton-Cholesky can emit a
ConvergenceWarning when switching optimizers, then successfully converge in
L-BFGS. Keep the original strict failures and inspect Source internal status.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import warnings
from unittest.mock import patch
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
import sklearn.linear_model._logistic as logistic
import sklearn.linear_model._glm._newton_solver as newton


def run(report, output):
    data = json.loads(report.read_text())
    assert data['solver'] == 'newton-cholesky'
    original = newton.NewtonCholeskySolver.solve
    records = []
    for item in data['records']:
        if not item['differences']:
            continue
        c = item['config']
        assert c['cw'] == 'negative' and c['intercept'] == 1
        masses = item['effective_class_masses']
        total = sum(masses.values())
        assert total > 0 and min(masses.values()) < 0
        # Holding all feature coefficients fixed, decreasing the intercept of
        # a negative-mass class by t makes its weighted loss asymptotic to
        # t * class_mass / total_mass. L2 does not penalize that intercept.
        slopes = {label: value/total for label, value in masses.items() if value < 0}
        rng = np.random.RandomState(4810+c['k'])
        x = rng.normal(size=(61, 5)); x[abs(x) < .4] = 0
        query = rng.normal(size=(11, 5)); query[abs(query) < .4] = 0
        classes = np.array([-7, 4, 19, 30, 45])[:c['k']]
        probabilities = np.arange(c['k'], 0, -1, dtype=float)**2
        probabilities /= probabilities.sum()
        index = rng.choice(c['k'], 61, p=probabilities)
        index[:c['k']] = np.arange(c['k'])
        y = classes[index]
        weight = rng.uniform(.1, 2, 61); weight[::13] = 0
        train = csr_matrix(x) if c['storage'] % 2 else x
        statuses = []

        def capture(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            statuses.append(dict(converged=bool(self.converged), iteration=int(self.iteration),
                fallback=bool(self.use_fallback_lbfgs_solve)))
            return result

        with warnings.catch_warnings(record=True) as caught, patch.object(logistic.NewtonCholeskySolver, 'solve', capture):
            warnings.simplefilter('always')
            model = LogisticRegression(solver='newton-cholesky', C=.7, tol=1e-9,
                max_iter=c['maxiter'], fit_intercept=True, multi_class=c['multi'],
                class_weight={int(classes[0]): -.1}).fit(train, y, sample_weight=weight)
        assert statuses
        assert np.allclose(model.coef_, item['source_model']['coefficients'], rtol=0, atol=0)
        native_status = bool(int(item['stdout'].splitlines()[0].split()[1]))
        actual_status = all(s['converged'] for s in statuses)
        if 'converged' in item['differences']:
            assert actual_status == native_status, 'actual Source solver convergence differs'
        records.append(dict(case=item['case'], strict_differences=item['differences'],
            negative_intercept_ray_slopes=slopes, objective_unbounded_below=True,
            source_internal_statuses=statuses, native_converged=native_status,
            actual_source_converged=actual_status,
            source_warning_messages=[str(w.message) for w in caught]))
    output.write_text(json.dumps(dict(report=str(report.resolve()),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        source_solver_sha256=hashlib.sha256(Path(newton.__file__).read_bytes()).hexdigest(),
        records=records, diagnostics_verified=True, strict_numerical_parity=False), indent=2)+'\n')
    print('Signed-mass Cholesky trajectory/status diagnostics:', len(records), 'cases', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    run(a.report, a.output)
