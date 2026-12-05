"""Evaluate CV discrepancies without weakening or removing strict failures."""
from pathlib import Path
import argparse
import hashlib
import json
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfBinomialLoss, HalfMultinomialLoss


def run(report, output, sparse=False, typed=False):
    audit = json.loads(report.read_text())
    assert audit['solver'] == 'newton-cholesky'
    records = []
    for item in audit['records']:
        if not item['differences']:
            continue
        c, number = dict(item['config']), item['case']
        k = c['k']
        if typed:
            assert k == 2 and number % 2 == 1
            c.update(multi='ovr', tol=1e-9)
        n, p = (49, 3) if typed else (83, 4)
        rng = np.random.RandomState((1337 if typed else 1731)+k)
        x = rng.normal(size=(n, p)); rng.normal(size=(9 if typed else 13, p))
        if sparse:
            x[abs(x) < .6] = 0
        if typed:
            index = np.arange(n) % k
        else:
            latent = x@rng.normal(size=(p, k))+rng.normal(size=(n, k))*1.5
            index = latent.argmax(axis=1)
            index[:6*k] = np.tile(rng.permutation(k), 6)
        weight = rng.uniform(.2, 2, n)
        if not typed:
            weight[::17] = 0
        factors = np.array([n/(k*np.sum(index == j)) if number % 3 == 0
            else np.linspace(.4, 2, k)[j] if number % 3 == 1 else 1. for j in range(k)])
        effective = (weight if c['weighted'] else np.ones(n))*factors[index]
        if sparse:
            from compare_logistic_cv_sparse import raw_matrix
            from scipy.sparse import csr_matrix
            matrix = raw_matrix(x) if c['raw'] else csr_matrix(x)
        else:
            matrix = x
        actual = {}
        for line in item['native_output'].splitlines():
            name, *values = line.split()
            actual[name] = np.array(list(map(float, values)))
        wanted = item['source_expected']
        paths = np.asarray(wanted['paths'])
        native_paths = actual['paths'].reshape(paths.shape, order='F')
        count_key = 'native_iterations' if typed else 'class_iterations'
        counts = np.asarray(wanted[count_key])
        native_counts = actual[count_key].reshape(counts.shape, order='F')
        if typed:
            counts = counts[None, :, :]
            native_counts = native_counts[None, :, :]
        checks = []
        for head, fold, column in np.argwhere(counts != native_counts):
            train = actual['train'+str(fold+1)].astype(int)-1
            alpha = 1/(wanted['grid'][column]*effective[train].sum())
            binary = c['multi'] == 'ovr'
            objective = LinearModelLoss(base_loss=HalfBinomialLoss() if binary else HalfMultinomialLoss(n_classes=2),
                fit_intercept=bool(c['intercept']))
            target = (index[train] == (1 if typed else head)).astype(float) if binary else index[train].astype(float)
            entry = dict(head=int(head), fold=int(fold), column=int(column),
                source_iterations=int(counts[head, fold, column]), native_iterations=int(native_counts[head, fold, column]),
                duplicate_C=bool(column > 0 and wanted['grid'][column] == wanted['grid'][column-1]),
                actual_full_optimizer_point=binary)
            for name, values in [('source', paths), ('native', native_paths)]:
                row = values[head, fold, column]
                point = row if binary else np.stack([-row, row]).ravel(order='F')
                loss = objective.loss(point, matrix[train], target, effective[train], alpha)
                g = objective.gradient(point, matrix[train], target, effective[train], alpha)
                entry[name] = dict(loss=float(loss), gradient_infinity_norm=float(abs(g).max()))
            if c['tol'] > 0:
                assert binary and entry['duplicate_C']
                assert abs(entry['source_iterations']-entry['native_iterations']) == 1
                assert max(entry[name]['gradient_infinity_norm'] for name in ['source', 'native']) <= c['tol']
                assert abs(entry['source']['loss']-entry['native']['loss']) < 1e-13
            checks.append(entry)
        if c['tol'] > 0:
            assert set(item['differences']) <= {'class_iterations', 'class_best', 'native_iterations'}
            assert item['metrics']['paths'] < 1e-13
        else:
            assert set(item['differences']) <= {'paths', 'class_iterations', 'native_iterations'}
        duplicate_selection = None
        if 'class_best' in item['differences']:
            selected = actual['class_best'].astype(int)-1
            expected_selected = np.asarray(wanted['class_best']).ravel(order='F').astype(int)-1
            grid = np.asarray(wanted['grid'])
            assert np.array_equal(grid[selected], grid[expected_selected])
            duplicate_selection = dict(actual_C_values_identical=True,
                differing_indices=int(np.sum(selected != expected_selected)),
                maximum_score_difference=item['metrics']['class_scores'])
        records.append(dict(case=number, zero_tolerance=c['tol'] == 0,
            strict_differences=item['differences'], maximum_path_difference=item['metrics']['paths'],
            reconstruction=None if c['multi'] == 'ovr' else
                'negative/positive public binary multinomial rows; hidden full optimizer points not available',
            checks=checks, duplicate_C_selection=duplicate_selection))
    output.write_text(json.dumps(dict(report=str(report.resolve()), report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        records=records, diagnostics_verified=True, strict_parity=False,
        zero_tolerance_path_parity_unresolved=any(t['zero_tolerance'] and 'paths' in t['strict_differences'] for t in records)), indent=2)+'\n')
    print('Cholesky CV layout diagnostics:', len(records), 'cases; strict failures retained', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--sparse', action='store_true')
    ap.add_argument('--typed', action='store_true')
    a = ap.parse_args()
    run(a.report, a.output, a.sparse, a.typed)
