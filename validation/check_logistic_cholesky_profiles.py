"""Coherent Newton-Cholesky builds and unfiltered primary-source comparisons.

Reports retain strict comparison failures; successful execution of this runner
does not imply numerical parity. Dependencies are a frozen full-package archive.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    work, deps = a.work_dir.resolve(), a.deps.resolve()
    work.mkdir(parents=True, exist_ok=True)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent) + os.pathsep + os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    spec = importlib.util.spec_from_file_location('cg_profiles', root/'validation/check_logistic_newton_cg_profiles.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    modules = old.affected_modules(root)
    # The symmetric adapter is an upstream dependency, outside the reverse closure.
    modules.insert(0, ('sklearn_symmetric_solve', root/'src/sklearn_symmetric_solve.f90'))
    tests = old.TESTS + ['test_logistic_newton_cholesky']
    drivers = old.DRIVERS + ['reference_logistic_cholesky_driver', 'reference_symmetric_step_driver']
    vendor = sorted((root/'vendor/lapack-symmetric/src').iterdir())
    vendor = [p for p in vendor if p.suffix.lower() == '.f90']
    inputs = [p for folder in ['src', 'test', 'app', 'example', 'vendor', 'LICENSES']
              for p in (root/folder).rglob('*') if p.is_file() and p.suffix.lower() in {'.f90', '.c', '.h', '.json', '.toml', '.md'}
              and p.name != 'temp_temp.txt']
    inputs += list((root/'validation').glob('*.py'))
    inputs += [p for p in deps.iterdir() if p.is_file()]
    inputs += [fc, Path(sys.executable), root/'fpm.toml', root/'LICENSE', root/'THIRD_PARTY_NOTICES.md']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in inputs}
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects = []

    def run(command, **kwargs):
        return subprocess.run(list(map(str, command)), stdin=subprocess.DEVNULL, **kwargs)

    for source in vendor:
        obj = work/('sym_vendor_'+source.stem+'.o')
        run([fc, *flags, *checked, '-c', source, '-o', obj], check=True)
        objects.append(obj)
    for name, source in modules:
        obj = work/(name+'.o')
        scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' and name in {
            'sklearn_symmetric_solve', 'sklearn_logistic_lbfgs', 'sklearn_logistic_newton_cg',
            'sklearn_logistic_newton_cholesky', 'sklearn_linear_model', 'sklearn_search_adapters'} else checked
        run([fc, *flags, *scoped, '-c', source, '-o', obj], check=True)
        objects.append(obj)
    binaries, native, audits = {}, [], {}
    for folder, names in [('test', tests), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            run([fc, *flags, *checked, root/folder/(name+'.f90'), *objects,
                 deps/'dependency.a', '-static-libgfortran', deps/'windows_locale_copy.o',
                 '-Wl,--wrap=setlocale', '-o', exe], check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = run([exe], capture_output=True, text=True)
                native.append(dict(program=name, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, p.returncode, flush=True)
                assert p.returncode == 0, native[-1]
    routes = [
        ('core', 'compare_logistic_cholesky.py', 'reference_logistic_cholesky_driver', False),
        ('symmetric', 'compare_symmetric_step.py', 'reference_symmetric_step_driver', False),
        ('controls', 'compare_logistic_controls.py', 'reference_logistic_controls_driver', True),
        ('warm', 'compare_logistic_warm.py', 'reference_logistic_warm_driver', True),
        ('layouts', 'compare_logistic_cv_layouts.py', 'reference_logistic_cv_layouts_driver', True),
        ('sparse_cv', 'compare_logistic_cv_sparse.py', 'reference_logistic_cv_sparse_driver', True),
        ('typed_cv', 'compare_logistic_cv_controls.py', 'reference_logistic_cv_driver', True),
        ('automatic_cv', 'compare_logistic_cv_lbfgs.py', 'reference_logistic_cv_driver', True),
    ]
    for key, script, driver, select in routes:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        command = [sys.executable, root/'validation'/script, '--executable', binaries[driver]['path'], '--report', report]
        if select:
            command += ['--solver', 'newton-cholesky']
        p = run(command)
        nested = json.loads(report.read_text())
        assert p.returncode == int(bool(nested['failures'])), (key, p.returncode)
        audits[key] = dict(path=str(report.resolve()), sha256=sha(report), failures=nested['failures'])
    assert frozen == {p: sha(p) for p in frozen}, 'validation inputs changed during run'
    a.report.write_text(json.dumps(dict(profile=a.profile, inputs_sha256=frozen,
        binaries=binaries, objects_sha256={str(p): sha(p) for p in objects},
        native=native, audits=audits, strict_parity=not any(t['failures'] for t in audits.values())), indent=2)+'\n')


if __name__ == '__main__':
    main()
