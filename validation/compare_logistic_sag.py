"""SAG/SAGA logistic kernels and every warm-memory array versus sklearn 1.6.1."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model._sag import sag_solver
from compare_logistic_liblinear import raw_matrix


def fixtures():
    for saga, c, p, bias, storage, reg, cap in itertools.product(range(2), [1, 3], [3, 11], range(2), range(3), range(3), [0, 2, 300]):
        alpha, beta = [(1., 0.), (0., .2), (.7, .2)][reg]
        yield dict(n=37, p=p, c=c, bias=bias, storage=storage, saga=saga, alpha=alpha,
            beta=beta, cap=cap, seed=17 if reg % 2 else 0, kind='ordinary')
    for saga, c, storage, kind in itertools.product(range(2), [1, 3], range(3), ['rescale', 'zero', 'threshold']):
        yield dict(n=61, p=3, c=c, bias=1, storage=storage, saga=saga,
            alpha=10000. if kind == 'rescale' else .1, beta=.03 if kind == 'rescale' else 8.,
            cap=100, seed=313, kind=kind)


def run(executable, report, start=0, limit=None):
    import sklearn.linear_model._sag as source
    import sklearn.linear_model._sag_fast as fast
    import sklearn.utils._seq_dataset as dataset
    import sklearn._loss._loss as loss
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in [executable, Path(__file__), Path(source.__file__), Path(fast.__file__), Path(dataset.__file__), Path(loss.__file__)]}
    records = []
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-sag-inputs-') as temporary:
        path = Path(temporary)/'input.txt'
        for number, c in enumerate(fixtures()):
            if number < start or limit is not None and number >= start+limit:
                continue
            n, p, k = c['n'], c['p'], c['c']
            rng = np.random.RandomState(1907+n+p+k)
            x = rng.normal(size=(n, p)); x[abs(x) < .6] = 0
            target = rng.randint(0, 2 if k == 1 else k, n)
            target[:2 if k == 1 else k] = np.arange(2 if k == 1 else k)
            weight = rng.uniform(.2, 1.3, n); weight[::13] = 0
            initial = rng.normal(size=(k, p+c['bias']))*.1
            if c['kind'] == 'zero':
                x[:] = 0
            if c['kind'] == 'threshold':
                initial *= 400
            operand = x if c['storage'] == 0 else csr_matrix(x) if c['storage'] == 1 else raw_matrix(x)
            controls = [(c['alpha'], c['beta'], 0), (.3*c['alpha'], 2*c['beta'], 1), (c['alpha'], c['beta'], 0)]
            rows = [' '.join(map(str, [n, p, k, c['bias'], c['storage'], c['saga'], c['seed'], len(controls), c['cap'], 1e-7]))]
            rows += [' '.join(format(v, '.17g') for v in row) for row in x]
            rows += [' '.join(map(str, target)), ' '.join(format(v, '.17g') for v in weight)]
            rows += [' '.join(format(v, '.17g') for v in row) for row in initial]
            rows += [' '.join(map(str, row)) for row in controls]
            path.write_text('\n'.join(rows)+'\n')
            source_rng = np.random.RandomState(c['seed'])
            memory = {'coef': initial.T.copy(order='C')}
            expected = []
            error = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    for alpha, beta, retain in controls:
                        if not retain:
                            memory = {'coef': memory['coef']}
                        _, iterations, memory = sag_solver(operand, target.astype(float), sample_weight=weight,
                            loss='log' if k == 1 else 'multinomial', alpha=alpha, beta=beta,
                            max_iter=c['cap'], tol=1e-7, random_state=source_rng, check_input=False,
                            warm_start_mem=memory, is_saga=bool(c['saga']))
                        expected.append(dict(iterations=int(iterations), converged=iterations != c['cap'],
                            num_seen=int(memory['num_seen']), point=memory['coef'].T.copy(),
                            sum_gradient=memory['sum_gradient'].T.copy(), gradient_memory=memory['gradient_memory'].T.copy(),
                            intercept_sum_gradient=memory['intercept_sum_gradient'].copy(), seen=memory['seen'].copy()))
                except (ZeroDivisionError, ValueError) as exc:
                    error = type(exc).__name__+': '+str(exc)
            native = subprocess.run([str(executable), str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
            differences, stages = [], []
            if error:
                if not native.returncode:
                    differences.append('source rejection')
            elif native.returncode:
                differences.append('native execution')
            else:
                lines = native.stdout.splitlines()
                for stage, wanted in enumerate(expected):
                    block = lines[6*stage:6*stage+6]
                    meta = list(map(int, block[0].split()))
                    failed, metrics = [], {}
                    if meta != [stage+1, wanted['iterations'], int(wanted['converged']), wanted['num_seen']]:
                        failed.append('metadata')
                    for line, name in enumerate(['point', 'sum_gradient', 'gradient_memory', 'intercept_sum_gradient', 'seen'], 1):
                        actual = np.fromstring(block[line], sep=' ')
                        values = wanted[name].ravel(order='F')
                        if not np.allclose(actual, values, rtol=3e-7, atol=3e-9, equal_nan=True):
                            failed.append(name)
                        metrics[name] = float(abs(actual-values).max())
                    if failed:
                        differences.append('stage'+str(stage+1))
                    stages.append(dict(differences=failed, metrics=metrics, source_iterations=wanted['iterations'],
                        source_num_seen=wanted['num_seen'], native_metadata=meta))
            records.append(dict(case=number, config=c, differences=differences, stages=stages,
                source_error=error, source_warnings=[str(w.message) for w in caught], stdout=native.stdout, stderr=native.stderr))
    assert frozen == {p: sha(p) for p in frozen}
    failures = [r['case'] for r in records if r['differences']]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records), failures=failures,
        paired_rejections=sum(bool(r['source_error']) and not r['differences'] for r in records),
        records=records, inputs_sha256=frozen), indent=2)+'\n')
    print('Logistic SAG/SAGA:', len(records), 'cases; strict differences:', failures, flush=True)
    return not failures


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(), a.report, a.start, a.limit))
