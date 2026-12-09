"""Validate assert_all_finite against sklearn 1.6.1.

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
OUT = ROOT/'validation/results/finiteness'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    import scipy
    import scipy.sparse as sp
    import sklearn
    from sklearn.utils import assert_all_finite
    from sklearn.utils._array_api import get_namespace
    assert (sklearn.__version__, np.__version__, scipy.__version__) == ('1.6.1', '2.2.6', '1.15.3')
    assert not sklearn.get_config()['assume_finite']
    namespace, _ = get_namespace(np.array([1.]))
    assert type(namespace).__name__ == '_NumPyAPIWrapper'
    OUT.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='fsklearn-finiteness-')).resolve()
    old = ROOT/'validation/results/gaussian_shared_numerics'
    deps = Path((old/'workspace.txt').read_text().strip())/'deps'
    artifacts = json.loads((old/'report.json').read_text())['artifacts']
    assert all(sha(p) == h for p, h in artifacts.items())
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env = dict(os.environ, PATH=str(fc.parent)+os.pathsep+os.environ['PATH'])
    paths = ['src/sklearn_finiteness.f90', 'src/sklearn.f90', 'src/sklearn_batches.f90',
             'src/sklearn_symmetry.f90', 'test/test_finiteness.f90', 'test/test_batches.f90',
             'test/test_symmetry.f90', 'app/reference_finiteness_driver.f90',
             'validation/check_finiteness.py', 'validation/finiteness_sources.json',
             'THIRD_PARTY_NOTICES.md']
    frozen = {str(ROOT/p): sha(ROOT/p) for p in paths}
    source_hashes = json.loads((ROOT/'validation/finiteness_sources.json').read_text())['source_hashes']
    assert all(sha(p) == h for p, h in source_hashes.items())
    result = dict(workspace=str(work), inputs=frozen, dependencies=artifacts,
                  reference_sources=source_hashes, compiler_sha256=sha(fc), profiles={},
                  reference_namespace=type(namespace).__module__+'.'+type(namespace).__name__)
    cases = []
    for kind in range(1, 5):
        for rank in range(16):
            shape = () if rank == 0 else (2,) if rank == 1 else (2,)+(1,)*(rank-2)+(2,)
            size = int(np.prod(shape))
            patterns = [([1.]*size, [0.]*size),
                        ([np.nan]+[0.]*(size-1), [0.]*size),
                        ([np.inf]+[0.]*(size-1), [0.]*size)]
            if size >= 4:
                patterns += [([0., np.nan, np.inf, 0.], [0.]*size),
                             ([0., np.inf, np.nan, 0.], [0.]*size)]
            if kind >= 3:
                patterns += [([np.nan]+[0.]*(size-1), [np.inf]+[0.]*(size-1))]
            layouts = [0, 1] if 1 <= rank <= 3 else [0]
            for re, im in patterns:
                for allow in [False, True]:
                    for layout in layouts:
                        cases.append((kind, shape, layout, allow, re, im))
            if rank:
                cases.append((kind, (0,)+(1,)*(rank-1), 0, False, [], []))
    for kind in [5, 6, 7, 8]:
        for re in [[1., 2.], [], [np.nan, 0.], [np.inf, np.nan], [0., np.nan]]:
            if kind in [5, 6] and not np.all(np.isfinite(re)):
                continue
            for allow in [False, True]:
                for layout in ([0, 2] if kind in [7, 8] else [0]):
                    cases.append((kind, (len(re),), layout, allow, re, [0.]*len(re)))

    def source_array(case):
        kind, shape, layout, allow, re, im = case
        dtype = {1:np.float64, 2:np.float32, 3:np.complex128, 4:np.complex64,
                 5:np.int32, 6:np.bool_, 7:np.float64, 8:np.float64}[kind]
        a = np.array(re, dtype=dtype)
        if kind in [3, 4]:
            a.imag = im
        if kind in [7, 8]:
            constructor = sp.csr_matrix if kind == 7 else sp.csc_matrix
            out = constructor((a, np.zeros(len(a), dtype=int), [0, len(a)]), shape=(1, 1))
            if layout == 2:
                # Mutate only the active pointer, retaining unused data capacity.
                out.indptr[-1] = max(0, len(a)-1)
            return out
        a = a.reshape(shape, order='F')
        if layout == 1:
            buffer = np.empty((shape[0]*2,)+shape[1:], dtype=dtype, order='F')
            buffer[::2] = a
            a = buffer[::2]
        return a

    def frame(case):
        kind, shape, layout, allow, re, im = case
        dims = shape+(1,)*(15-len(shape))
        parts = [f'{kind} {len(shape)} {layout} {int(allow)}\n',
                 ' '.join(map(str, dims))+'\n']
        if len(re):
            parts += [' '.join(f'{v:.17g}' for v in re)+'\n',
                      ' '.join(f'{v:.17g}' for v in im)+'\n']
        return ''.join(parts)

    expected = []
    for case in cases:
        try:
            assert_all_finite(source_array(case), allow_nan=case[3],
                              estimator_name='DemoEstimator', input_name='X')
        except ValueError as error:
            expected.append(str(error))
        else:
            expected.append(None)
    valid = [case for case, message in zip(cases, expected) if message is None]
    invalid = [(case, message) for case, message in zip(cases, expected) if message is not None]
    input_file = work/'input.txt'
    input_file.write_text(''.join(map(frame, valid)))
    result.update(cases=len(cases), valid=len(valid), matching_rejections=len(invalid),
                  input_sha256=sha(input_file),
                  expected_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())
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
            for module in ['sklearn_batches', 'sklearn_symmetry', 'sklearn_finiteness']:
                obj = folder/(module+'.o')
                opts = ['-O3'] if profile == 'optimized' and module == 'sklearn_finiteness' else checked
                run([fc, *flags, *opts, '-c', ROOT/'src'/(module+'.f90'), '-o', obj],
                    stdout=log, stderr=subprocess.STDOUT)
                objects.append(obj)
            run([fc, *flags, *checked, '-c', ROOT/'src/sklearn.f90', '-o', folder/'facade.o'],
                stdout=log, stderr=subprocess.STDOUT)
            facade = folder/'test_finiteness_facade.f90'
            facade.write_text((ROOT/'test/test_finiteness.f90').read_text().replace('use sklearn_finiteness,', 'use sklearn,'))
            for name, path in [('native', ROOT/'test/test_finiteness.f90'), ('facade', facade),
                               ('batches', ROOT/'test/test_batches.f90'),
                               ('symmetry', ROOT/'test/test_symmetry.f90'),
                               ('reference', ROOT/'app/reference_finiteness_driver.f90')]:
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
            assert output.read_text().split() == ['PASS']*len(valid)
            rejections = []
            for index, (case, message) in enumerate(invalid):
                p = subprocess.run([str(folder/'reference.exe')], input=frame(case), text=True,
                                   capture_output=True, env=env)
                assert p.returncode != 0, (index, case)
                assert p.stdout.startswith('fscikit-learn: '), (index, p)
                got = p.stdout.removeprefix('fscikit-learn: ').rstrip('\n')
                assert got == message, (index, case, got, message)
                rejections.append(dict(case=case, message=got, returncode=p.returncode))
            dest = OUT/(profile+'_rejections.json')
            dest.write_text(json.dumps(rejections, indent=2)+'\n')
            result['profiles'][profile] = dict(cases=len(cases), valid=len(valid),
                matching_rejections=len(invalid), commands=commands, native=True, facade=True,
                output_sha256=sha(output), rejection_sha256=sha(dest))
        print(profile, len(cases), 'cases and', len(invalid), 'matching rejections', flush=True)
    for key in ['output_sha256','rejection_sha256']:
        assert result['profiles']['checked'][key] == result['profiles']['optimized'][key]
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
