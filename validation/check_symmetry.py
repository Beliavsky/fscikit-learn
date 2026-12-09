"""Validate dense/CSR/CSC check_symmetric against sklearn 1.6.1.

Compiles the current module/facade against the audited previous dependency
snapshot. Tests raw sparse storage, quiet IEEE behavior and matching errors.
"""
from pathlib import Path
import hashlib
import inspect
import json
import os
import stat
import subprocess
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/symmetry'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    import scipy
    import scipy.sparse as sp
    import sklearn
    from sklearn.utils import check_symmetric
    assert (sklearn.__version__, np.__version__, scipy.__version__) == ('1.6.1', '2.2.6', '1.15.3')
    OUT.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='fsklearn-symmetry-')).resolve()
    old = ROOT/'validation/results/gaussian_shared_numerics'
    deps = Path((old/'workspace.txt').read_text().strip())/'deps'
    artifacts = json.loads((old/'report.json').read_text())['artifacts']
    assert all(sha(p) == h for p, h in artifacts.items())
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env = dict(os.environ, PATH=str(fc.parent)+os.pathsep+os.environ['PATH'])
    paths = ['src/sklearn_symmetry.f90', 'src/sklearn.f90', 'src/sklearn_batches.f90',
             'test/test_symmetry.f90', 'test/test_batches.f90', 'app/reference_symmetry_driver.f90',
             'validation/check_symmetry.py', 'validation/symmetry_sources.json',
             'THIRD_PARTY_NOTICES.md']
    frozen = {str(ROOT/p): sha(ROOT/p) for p in paths}
    reference_sources = [Path(inspect.getsourcefile(check_symmetric)),
                         Path(inspect.getsourcefile(np.isclose.__wrapped__)),
                         Path(inspect.getsourcefile(sp.csr_matrix._binopt))]
    source_hashes = {str(p): sha(p) for p in reference_sources}
    result = dict(workspace=str(work), inputs=frozen, dependencies=artifacts,
                  reference_sources=source_hashes, compiler_sha256=sha(fc), profiles={})
    cases = []

    def add(array, tol=1.e-10, warn=True, fail=False):
        cases.append((array, tol, warn, fail))

    bases = [np.empty((0, 0)), np.zeros((1, 1)), np.eye(3),
             np.array([[1., 1024.001], [1024., 2.]]),
             np.array([[1., 1.e-10], [0., 2.]]),
             np.array([[1., 2.], [4., 3.]]),
             np.array([[np.inf, np.inf], [np.inf, -np.inf]]),
             np.array([[np.inf, np.inf], [-np.inf, np.inf]]),
             np.array([[np.nan, 2.], [2., 3.]]),
             np.array([[1.e308, 1.e308], [0., -1.e308]]),
             np.array([[-0., 0.], [-0., -0.]]),
             np.array([[0., np.nextafter(0., 1.)], [0., 0.]])]
    rng = np.random.RandomState(815)
    for n in [1, 2, 3, 7, 17]:
        for _ in range(8):
            a = rng.randn(n, n)
            a[rng.rand(n, n) < .6] = 0
            bases += [a, a+a.T]
    tolerances = [1.e-10, 0., -1., 1.e-5, np.nan, np.inf, -np.inf]
    for a in bases:
        for constructor in [lambda x: x.copy(), sp.csr_matrix, sp.csc_matrix]:
            for tol in tolerances:
                for warn in [False, True]:
                    add(constructor(a), tol, warn)
    # Raw storage cases exercise global canonical/general dispatch, first-touch
    # reversal, duplicate summation order and exact zero elimination.
    for constructor in [sp.csr_matrix, sp.csc_matrix]:
        for n in [1, 2, 3, 7, 17]:
            for _ in range(20):
                ptr, idx, data = [0], [], []
                for row in range(n):
                    count = rng.randint(0, 2*n+1)
                    idx.extend(rng.randint(0, n, count).tolist())
                    data.extend(rng.choice([0., -0., 1., -1., 1.e-12, 1.e16, -1.e16,
                                            1.e308, -1.e308, np.nan, np.inf, -np.inf], count).tolist())
                    ptr.append(len(idx))
                a = constructor((data, idx, ptr), shape=(n, n))
                for tol in [1.e-10, 0., np.nan]:
                    add(a.copy(), tol, bool(rng.randint(2)))
    # Source's exception switch is also valid for symmetric matrices.
    for constructor in [lambda x: x.copy(), sp.csr_matrix, sp.csc_matrix]:
        add(constructor(np.eye(3)), fail=True)
    invalid = []
    for constructor in [lambda x: x.copy(), sp.csr_matrix, sp.csc_matrix]:
        for shape in [(2, 3), (0, 2)]:
            invalid.append((constructor(np.zeros(shape)), 1.e-10, True, False))
        for warn in [True, False]:
            invalid.append((constructor(np.array([[1., 2.], [3., 4.]])), 1.e-10, warn, True))

    def frame(case):
        a, tol, warn, fail = case
        mode = 1 if not sp.issparse(a) else 2 if a.format == 'csr' else 3
        values = a.ravel() if mode == 1 else a.data
        parts = [f'{mode} {a.shape[0]} {a.shape[1]} {len(values)} {tol:.17g} {int(warn)} {int(fail)}\n']
        if mode != 1:
            parts += [' '.join(map(str, a.indptr+1))+'\n']
            if len(values):
                parts += [' '.join(map(str, a.indices+1))+'\n']
        if len(values):
            parts += [' '.join(f'{v:.17g}' for v in values)+'\n']
        return ''.join(parts)

    def reference(case):
        a, tol, warn, fail = case
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='ignore'):
            warnings.simplefilter('always')
            out = check_symmetric(a, tol=tol, raise_warning=warn, raise_exception=fail)
        return out, out is a, sum(issubclass(w.category, UserWarning) for w in caught)

    expected = [reference(c) for c in cases]
    input_file = work/'input.txt'
    input_file.write_text(''.join(map(frame, cases)))
    result.update(cases=len(cases), input_sha256=sha(input_file), matching_rejections=len(invalid))
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    executables = []
    for profile in ['checked', 'optimized']:
        folder = work/profile
        folder.mkdir()
        flags = ['-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface',
                 '-I'+str(folder), '-I'+str(deps), '-J'+str(folder)]
        commands = []
        with (OUT/(profile+'.log')).open('w') as log:
            def run(args, **kwargs):
                commands.append(list(map(str, args)))
                return subprocess.run(list(map(str, args)), env=env, check=True, **kwargs)

            objects = []
            for module in ['sklearn_batches', 'sklearn_symmetry']:
                obj = folder/(module+'.o')
                opts = ['-O3'] if profile == 'optimized' and module == 'sklearn_symmetry' else checked
                run([fc, *flags, *opts, '-c', ROOT/'src'/(module+'.f90'), '-o', obj],
                    stdout=log, stderr=subprocess.STDOUT)
                objects.append(obj)
            run([fc, *flags, *checked, '-c', ROOT/'src/sklearn.f90', '-o', folder/'facade.o'],
                stdout=log, stderr=subprocess.STDOUT)
            facade = folder/'test_symmetry_facade.f90'
            facade.write_text((ROOT/'test/test_symmetry.f90').read_text().replace('use sklearn_symmetry,', 'use sklearn,'))
            for name, path in [('native', ROOT/'test/test_symmetry.f90'), ('facade', facade),
                               ('batches', ROOT/'test/test_batches.f90'),
                               ('reference', ROOT/'app/reference_symmetry_driver.f90')]:
                exe = folder/(name+'.exe')
                run([fc, *flags, *checked, path, *objects, deps/'dependency.a', deps/'windows_locale_copy.o',
                     '-static-libgfortran', '-Wl,--wrap=setlocale', '-Wl,--strip-debug', '-o', exe],
                    stdout=log, stderr=subprocess.STDOUT)
                executables.append(exe)
                if name != 'reference':
                    run([exe], stdout=log, stderr=subprocess.STDOUT)
            output, errors = folder/'output.txt', folder/'stderr.txt'
            with input_file.open() as stdin, output.open('w') as stdout, errors.open('w') as stderr:
                run([folder/'reference.exe'], stdin=stdin, stdout=stdout, stderr=stderr)
            tokens = iter(output.read_text().split())
            data_groups = 0
            for index, (wanted, symmetric, _) in enumerate(expected):
                header = [int(next(tokens)) for _ in range(4)]
                a = cases[index][0]
                assert header[:3] == [int(symmetric), *a.shape], (index, header, symmetric)
                count = header[3]
                if sp.issparse(a):
                    pointers = np.array([int(next(tokens)) for _ in range(a.shape[0]+1)])
                    indices = np.array([int(next(tokens)) for _ in range(count)])
                    assert count == wanted.nnz, (index, count, wanted.nnz)
                    assert np.array_equal(pointers, wanted.indptr+1), index
                    assert np.array_equal(indices, wanted.indices+1), index
                    values = wanted.data
                    data_groups += 2
                else:
                    assert count == wanted.size
                    values = wanted.ravel()
                got = np.array([float(next(tokens)) for _ in range(count)])
                # Exact finite values, infinities and NaN positions; decimal
                # frames also preserve signed zeros on these real64 values.
                assert np.array_equal(got, values, equal_nan=True), (index, cases[index], got, values)
                finite = np.isfinite(values)
                assert np.array_equal(got[finite].view(np.uint64), values[finite].view(np.uint64)), index
                data_groups += 2
            assert next(tokens, None) is None
            assert errors.read_text().count('fscikit-learn warning:') == sum(e[2] for e in expected)
            for index, case in enumerate(invalid):
                try:
                    reference(case)
                except ValueError:
                    pass
                else:
                    raise AssertionError(('source accepted invalid input', index))
                p = subprocess.run([str(folder/'reference.exe')], input=frame(case), text=True,
                                   capture_output=True, env=env)
                assert p.returncode != 0 and 'fscikit-learn:' in p.stdout, (index, p)
                assert 'fscikit-learn warning:' not in p.stderr
            result['profiles'][profile] = dict(cases=len(cases), groups=data_groups,
                matching_rejections=len(invalid), commands=commands, native=True, facade=True,
                output_sha256=sha(output), warnings=sum(e[2] for e in expected))
        print(profile, len(cases), 'exact cases and', len(invalid), 'matching rejections', flush=True)
    assert result['profiles']['checked']['output_sha256'] == result['profiles']['optimized']['output_sha256']
    assert all(sha(p) == h for p, h in {**frozen, **artifacts, **source_hashes}.items())
    cleanup = []
    for exe in executables:
        assert exe.resolve().is_relative_to(work) and exe.suffix == '.exe'
        for ancestor in [exe, *exe.parents]:
            assert not ancestor.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        cleanup.append(dict(path=str(exe), sha256=sha(exe), bytes=exe.stat().st_size))
        subprocess.run(['powershell.exe', '-NoProfile', '-Command',
                        "Remove-Item -LiteralPath '"+str(exe).replace("'", "''")+"'"], check=True)
        assert not exe.exists()
    assert not list(work.rglob('*.exe'))
    result.update(status='pass', cleanup=cleanup)
    (OUT/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print('PASS; removed', len(cleanup), 'owned executables', flush=True)


if __name__ == '__main__':
    main()
