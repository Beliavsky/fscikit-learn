"""Dense SPD generator: literal coordinates and explicit SVD-basis certificates.

SciPy DGESDD and the native Jacobi SVD choose different column signs. The
all-ones core makes that distinction observable; coordinate failures are
recorded as known gaps, never replaced with an aligned reference matrix.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import scipy
import sklearn
from sklearn.datasets import make_spd_matrix

ROOT = Path(__file__).resolve().parents[1]
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixtures():
    for n, seed in itertools.product([1, 2, 3, 5, 8, 16, 31, 64, 96], [0, 1, 7, 42, 2026, 2147483647]):
        yield dict(n=n, seed=seed, skip=0, mode=0)
        for skip in [0, 1, 17]:
            yield dict(n=n, seed=seed, skip=skip, mode=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--profile', required=True)
    args = parser.parse_args()
    cases = list(fixtures())
    payload = [str(len(cases))] + [' '.join(str(c[k]) for k in ['n', 'seed', 'skip', 'mode']) for c in cases]
    exe = args.executable.resolve()
    before = sha(exe)
    run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', text=True, capture_output=True)
    assert run.returncode == 0, (run.stdout[-1000:], run.stderr[-3000:])
    fields = []
    for line in run.stdout.splitlines():
        tokens = line.split()
        if tokens[0] == 'BEGIN':
            fields.append({})
        elif tokens[0] != 'END':
            assert tokens[0] not in fields[-1]
            fields[-1][tokens[0]] = np.array([float(x) for x in tokens[1:]])
    assert len(fields) == len(cases)
    checks, gaps, coordinate_matches = [], [], 0
    for index, (case, got) in enumerate(zip(cases, fields)):
        n, seed, skip = (case[k] for k in ['n', 'seed', 'skip'])
        assert got.keys() == {'matrix', 'basis', 'singular', 'diagonal', 'next', 'repeat_identity'}
        rng = np.random.RandomState(seed)
        rng.uniform(size=skip)
        # Keep the installed sklearn generator untouched as the coordinate oracle.
        reference = make_spd_matrix(n, random_state=rng)
        next_value = rng.uniform()
        control = np.random.RandomState(seed)
        control.uniform(size=skip)
        a = control.uniform(size=(n, n))
        diagonal = control.uniform(size=n)
        gram = a.T @ a
        x, basis = got['matrix'].reshape(n, n), got['basis'].reshape(n, n)
        core = np.ones((n, n)) + np.diag(diagonal)
        wanted = {
            'rng_diagonal': (got['diagonal'], diagonal, 0.),
            'rng_continuation': (got['next'], [next_value], 0.),
            'repeat_identity': (got['repeat_identity'], [1], 0.),
            'orthonormal_basis': (basis.T @ basis, np.eye(n), 2e-12),
            'gram_eigenvectors': (gram @ basis, basis * got['singular'], 2e-10),
            'singular_values': (got['singular'], scipy.linalg.svdvals(gram), 2e-10),
            'native_basis_construction': (x, basis @ core @ basis.T, 2e-12),
            'symmetry': (x, x.T, 2e-12),
            'source_spectrum': (np.linalg.eigvalsh(x), np.linalg.eigvalsh(reference), 2e-10),
            'source_trace': ([np.trace(x)], [np.trace(reference)], 2e-12),
            'source_log_determinant': ([np.linalg.slogdet(x)[1]], [np.linalg.slogdet(reference)[1]], 2e-9),
        }
        np.linalg.cholesky(x)
        assert np.linalg.slogdet(x)[0] == 1
        for name, (actual, expected, tolerance) in wanted.items():
            np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance, err_msg=str((case, name)))
            checks.append(dict(fixture=index, field=name, passed=True,
                               max_absolute_error=float(np.max(np.abs(np.asarray(actual)-expected), initial=0))))
        error = float(np.max(np.abs(x-reference)))
        if np.allclose(x, reference, atol=2e-10, rtol=2e-10):
            coordinate_matches += 1
        else:
            gaps.append(dict(fixture=index, **case, max_absolute_error=error,
                             reason='Jacobi and SciPy DGESDD SVD basis choices change seeded coordinates'))
    guards = []
    for case, message in [('zero', 'n_dim must be positive'), ('negative', 'n_dim must be positive'),
                          ('state_zero', 'n_dim must be positive'), ('seed', 'seed must be nonnegative')]:
        run = subprocess.run([str(exe), case], text=True, capture_output=True)
        output = run.stdout + run.stderr
        assert run.returncode != 0 and 'fscikit-learn:' in output and message in output, (case, output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output)
        try:
            make_spd_matrix(-1 if case == 'negative' else 2 if case == 'seed' else 0,
                            random_state=-1 if case == 'seed' else np.random.RandomState(0))
        except ValueError as error:
            source_error = type(error).__name__
        else:
            raise AssertionError(('Source did not reject', case))
        guards.append(dict(case=case, passed=True, expected=message, source_rejection=source_error))
    assert sha(exe) == before
    report = dict(verification_complete=True, profile=args.profile, fixtures=len(cases), comparison_groups=len(checks),
                  checks=checks, guards=guards, configurations=cases, literal_coordinate_matches=coordinate_matches,
                  literal_sklearn_parity=not gaps, known_literal_sklearn_gaps=gaps,
                  reference_adaptation=None, svd_certificates='Unchanged source spectra; native Gram basis/construction',
                  sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__,
                  executable_sha256=before, validator_sha256=sha(__file__),
                  source_sha256=sha(Path(sklearn.__file__).parent/'datasets/_samples_generator.py'),
                  inputs_sha256={p:sha(ROOT/p) for p in ['src/sklearn_spd_datasets.f90', 'src/sklearn_datasets.f90',
                      'src/sklearn_nystroem_svd.f90', 'app/reference_spd_datasets_driver.f90', 'test/test_spd_datasets.f90']})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'{len(cases)} SPD fixtures / {len(checks)} required groups / {len(guards)} guards passed; '
          f'{coordinate_matches} literal matrix matches, {len(gaps)} explicit SVD-coordinate gaps')


if __name__ == '__main__':
    main()
