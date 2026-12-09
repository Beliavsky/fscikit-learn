"""Exact sklearn 1.6.1 batching checks, checked/O3 and public facade integration.

Reuses a previously validated dependency snapshot; compiles the new module and
the current facade against it. Keeps evidence and removes only owned executables.
"""
from pathlib import Path
import hashlib
import inspect
import json
import os
import stat
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'validation/results/batches'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import sklearn
    from sklearn.utils import gen_batches, gen_even_slices
    assert sklearn.__version__ == '1.6.1'
    OUT.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='fsklearn-batches-')).resolve()
    baseline = ROOT / 'validation/results/gaussian_shared_numerics'
    deps = Path((baseline / 'workspace.txt').read_text().strip()) / 'deps'
    previous = json.loads((baseline / 'report.json').read_text())
    for path, digest in previous['artifacts'].items():
        assert sha(path) == digest, path
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env = dict(os.environ, PATH=str(fc.parent) + os.pathsep + os.environ['PATH'])
    paths = ['src/sklearn_batches.f90', 'src/sklearn.f90', 'src/sklearn_common.f90',
             'test/test_batches.f90', 'app/reference_batches_driver.f90',
             'validation/check_batches.py', 'THIRD_PARTY_NOTICES.md']
    frozen = {str(ROOT / p): sha(ROOT / p) for p in paths}
    source = Path(inspect.getsourcefile(inspect.unwrap(gen_batches)))
    result = dict(workspace=str(work), inputs=frozen, dependencies=previous['artifacts'],
                  sklearn=sklearn.__version__, reference_source=str(source),
                  reference_sha256=sha(source), compiler_sha256=sha(fc), profiles={})
    cases = []
    for n in range(1, 66):
        for b in range(1, 22):
            for option in [None, 0, 1, b, b+1, n, n+1]:
                cases.append((1, n, b, option))
            for option in [None, 1, max(1, n//2), n, n+1]:
                cases.append((2, n, b, option))
    h = 2**31 - 1
    cases += [(1, h, b, m) for b in [h, h-1, h//2] for m in [None, 0, 1, h]]
    cases += [(2, h, b, m) for b in [1, 2, 3, 7] for m in [None, 1, h]]
    invalid = [(1, 0, 1, None), (1, -1, 1, None), (1, 1, 0, None),
               (1, 1, -1, None), (1, 1, 1, -1), (2, 0, 1, None),
               (2, -1, 1, None), (2, 1, 0, None), (2, 1, -1, None),
               (2, 1, 1, 0), (2, 1, 1, -1)]

    def frame(case):
        mode, n, b, option = case
        return f'{mode} {n} {b} {int(option is not None)} {option or 0}\n'

    def reference(case):
        mode, n, b, option = case
        kwargs = {} if option is None else {
            'min_batch_size' if mode == 1 else 'n_samples': option}
        return [(s.start+1, s.stop) for s in
                (gen_batches if mode == 1 else gen_even_slices)(n, b, **kwargs)]

    expected = [reference(c) for c in cases]
    input_file = work / 'input.txt'
    input_file.write_text(''.join(map(frame, cases)))
    result['cases'] = len(cases)
    result['input_sha256'] = sha(input_file)
    result['expected_sha256'] = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
    executables = []
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    for profile in ['checked', 'optimized']:
        folder = work / profile
        folder.mkdir()
        flags = ['-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface',
                 '-I'+str(folder), '-I'+str(deps), '-J'+str(folder)]
        commands = []
        with (OUT / (profile+'.log')).open('w') as log:
            def run(args, **kwargs):
                commands.append(list(map(str, args)))
                return subprocess.run(list(map(str, args)), env=env, check=True, **kwargs)

            obj = folder / 'batches.o'
            run([fc, *flags, *(['-O3'] if profile == 'optimized' else checked), '-c',
                 ROOT / 'src/sklearn_batches.f90', '-o', obj], stdout=log, stderr=subprocess.STDOUT)
            # Compile the actual facade to prove the new names are exported.
            run([fc, *flags, *checked, '-c', ROOT / 'src/sklearn.f90', '-o', folder/'facade.o'],
                stdout=log, stderr=subprocess.STDOUT)
            facade_test = folder/'test_batches_facade.f90'
            facade_test.write_text((ROOT/'test/test_batches.f90').read_text().replace(
                'use sklearn_batches,', 'use sklearn,'))
            for name, source_file in [('native', ROOT/'test/test_batches.f90'),
                                      ('facade', facade_test),
                                      ('reference', ROOT/'app/reference_batches_driver.f90')]:
                exe = folder/(name+'.exe')
                run([fc, *flags, *checked, source_file, obj, deps/'dependency.a',
                     deps/'windows_locale_copy.o', '-static-libgfortran', '-Wl,--wrap=setlocale',
                     '-Wl,--strip-debug', '-o', exe], stdout=log, stderr=subprocess.STDOUT)
                executables.append(exe)
                if name != 'reference':
                    run([exe], stdout=log, stderr=subprocess.STDOUT)
            output = folder/'output.txt'
            with input_file.open() as stdin, output.open('w') as stdout:
                run([folder/'reference.exe'], stdin=stdin, stdout=stdout, stderr=log)
            lines = iter(output.read_text().splitlines())
            for case, wanted in zip(cases, expected):
                count = int(next(lines))
                got = [tuple(map(int, next(lines).split())) for _ in range(count)]
                assert got == wanted, (case, got, wanted)
            assert next(lines, None) is None
            for case in invalid:
                try:
                    reference(case)
                except ValueError:
                    pass
                else:
                    raise AssertionError(('reference accepted invalid input', case))
                rejected = subprocess.run([str(folder/'reference.exe')], input=frame(case),
                                          text=True, capture_output=True, env=env)
                assert rejected.returncode != 0 and 'fscikit-learn:' in rejected.stdout, case
            result['profiles'][profile] = dict(cases=len(cases), matching_rejections=len(invalid),
                native=True, facade=True, commands=commands, output_sha256=sha(output))
        print(profile, len(cases), 'exact cases,', len(invalid), 'matching rejections', flush=True)
    assert result['profiles']['checked']['output_sha256'] == result['profiles']['optimized']['output_sha256']
    assert all(sha(p) == h for p, h in frozen.items())
    assert all(sha(p) == h for p, h in previous['artifacts'].items())
    # Scope deletions to individually verified executables in this owned TEMP
    # directory. Refuse reparse points, including any ancestor of a target.
    cleanup = []
    for exe in executables:
        assert exe.resolve().is_relative_to(work) and exe.suffix == '.exe'
        for ancestor in [exe, *exe.parents]:
            assert not (ancestor.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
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
