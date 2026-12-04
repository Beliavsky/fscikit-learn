"""Fresh checked/O3 halving builds and retained search/validation integration."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

TESTS = ['test_halving', 'test_search', 'test_matrix_search', 'test_parameter_space',
         'test_validation', 'test_matrix_validation', 'test_make_scorer', 'test_scorers',
         'test_pipeline', 'test_pipeline_matrix', 'test_frozen', 'test_perceptron_search',
         'test_pa_validation_search']
DRIVERS = ['reference_halving_driver', 'reference_search_driver',
           'reference_matrix_search_driver', 'search_invalid_driver']
SCRIPTS = ['compare_halving.py', 'check_halving_memory.py', 'compare_search.py',
           'compare_matrix_search.py', 'check_search_invalid_inputs.py',
           'search_rank_certificate.py', 'compare_matrix_validation.py']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    deps, work = a.deps.resolve(), a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files = [root/'src/sklearn_search.f90', root/'src/sklearn_validation.f90', root/'src/sklearn.f90',
             root/'src/sklearn_parameter_space.f90', root/'src/sklearn_resampling.f90',
             root/'src/sklearn_numpy_ordering.f90', root/'src/sklearn_search_adapters.f90',
             *[root/'test'/(n+'.f90') for n in TESTS], *[root/'app'/(n+'.f90') for n in DRIVERS],
             *[root/'validation'/n for n in SCRIPTS], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', root/'LICENSES/scikit-learn-COPYING', *deps.glob('*')]
    frozen = {str(p): sha(p) for p in files}
    previous = subprocess.run(['git', 'show', '6d4aa7f:src/sklearn_search.f90'],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout
    current = (root/'src/sklearn_search.f90').read_text()
    marker = '  function integral_labels'
    assert previous[previous.index(marker):] == current[current.index(marker):], 'existing search procedures changed'
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects = []
    for module in ['sklearn_search', 'sklearn_validation', 'sklearn']:
        obj = work/(module+'.o')
        scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' and module == 'sklearn_search' else checked
        subprocess.run([str(fc), *flags, *scoped, '-c', str(root/'src'/(module+'.f90')), '-o', str(obj)],
                       stdin=subprocess.DEVNULL, check=True)
        objects.append(obj)
    binaries, native = {}, []
    for folder, names in [('test', TESTS), ('app', DRIVERS)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')),
                            *map(str, objects), str(deps/'dependency.a'), '-static-libgfortran',
                            str(deps/'windows_locale_copy.o'), '-Wl,--wrap=setlocale', '-o', str(exe)],
                           stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence = {}
    def run(key, script, arguments, generated=None):
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(root/'validation'/script), *arguments,
                        *(['--report', str(report)] if generated is None else [])],
                       stdin=subprocess.DEVNULL, check=True)
        if generated is not None:
            shutil.copy2(generated, report)
        result = json.loads(report.read_text())
        assert result.get('passed', True) and not result.get('failures', [])
        if key == 'halving':
            assert result['configurations'] == 121
            assert all(not c.get('errors') and c.get('paired_rejection', True) for c in result['checks'])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    exe = lambda n: binaries[n]['path']
    legacy_profile = 'release' if a.profile == 'optimized' else 'checked'
    run('halving', 'compare_halving.py', ['--executable', exe('reference_halving_driver')])
    run('memory', 'check_halving_memory.py', ['--executable', exe('reference_halving_driver')])
    run('legacy', 'compare_search.py', ['--executable', exe('reference_search_driver'), '--profile', legacy_profile],
        root/'validation/results'/('search_'+legacy_profile+'.json'))
    run('matrix', 'compare_matrix_search.py', ['--exe', exe('reference_matrix_search_driver')])
    run('guards', 'check_search_invalid_inputs.py', ['--executable', exe('search_invalid_driver'), '--profile', legacy_profile],
        root/'validation/results'/('search_invalid_'+legacy_profile+'.json'))
    assert frozen == {str(p): sha(p) for p in files}
    assert all(sha(b['path']) == b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True, profile=a.profile, evidence=evidence,
        native=native, binaries=binaries, inputs_sha256=frozen, retained_search_procedures=True,
        objects_sha256={str(p): sha(p) for p in objects}), indent=2)+'\n')
    print(a.profile, 'halving profile COMPLETE', flush=True)


if __name__ == '__main__':
    main()
