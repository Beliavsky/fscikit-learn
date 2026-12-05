"""Coherent logistic SAG/SAGA builds, Source matrices and retained regressions.

Strict differences remain in the report; completion is artifact verification,
not a declaration of universal sklearn numerical parity.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys


def affected_modules(root):
    sources, dependencies = {}, {}
    for path in (root/'src').glob('*.f90'):
        text = path.read_text()
        names = re.findall(r'(?im)^\s*module\s+(?!procedure\b|function\b|subroutine\b)(\w+)', text)
        if not names:
            continue
        assert len(names) == 1, path
        name = names[0].lower()
        sources[name] = path
        dependencies[name] = set(s.lower() for s in re.findall(r'(?im)^\s*use\s+(\w+)', text))
    affected = {'sklearn_logistic_sag', 'sklearn_logistic_liblinear', 'sklearn_linear_model', 'sklearn_sgd_clone', 'sklearn_search_adapters'}
    while True:
        expanded = affected | {n for n, d in dependencies.items() if d & affected}
        if expanded == affected:
            break
        affected = expanded
    order, done = [], set()
    while done != affected:
        ready = sorted(n for n in affected-done if not ((dependencies[n] & affected)-done))
        assert ready, 'module dependency cycle'
        order.extend(ready); done.update(ready)
    return [(n, sources[n]) for n in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    work, deps = a.work_dir.resolve(), a.deps.resolve()
    work.mkdir(parents=True, exist_ok=True); a.report.parent.mkdir(parents=True, exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    spec = importlib.util.spec_from_file_location('cg_profiles', root/'validation/check_logistic_newton_cg_profiles.py')
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    tests = old.TESTS + ['test_logistic_newton_cholesky', 'test_logistic_liblinear',
        'test_logistic_liblinear_clone', 'test_logistic_liblinear_wide', 'test_logistic_sag']
    drivers = old.DRIVERS + ['reference_logistic_liblinear_driver',
        'reference_logistic_liblinear_estimator_driver', 'reference_logistic_liblinear_cv_driver',
        'reference_logistic_sag_driver', 'reference_logistic_sag_estimator_driver', 'reference_logistic_sag_cv_driver']
    inputs = [p for folder in ['src', 'test', 'app', 'example', 'vendor', 'LICENSES']
        for p in (root/folder).rglob('*') if p.is_file() and p.suffix.lower() in {'.f90', '.c', '.h', '.json', '.toml', '.md'}]
    inputs += list((root/'validation').glob('*.py'))
    inputs += [p for p in deps.iterdir() if p.is_file()]
    inputs += [fc, Path(sys.executable), root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', root/'fpm.toml']
    import numpy, scipy, sklearn
    import sklearn.svm._liblinear as backend
    import sklearn.linear_model._logistic as source
    from threadpoolctl import threadpool_info
    inputs += [Path(backend.__file__), Path(source.__file__)]
    inputs += [p for p in (Path(backend.__file__).parent/'src/liblinear').glob('*') if p.is_file()]
    inputs += [Path(t['filepath']) for t in threadpool_info()]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p): sha(p) for p in inputs}
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects = []

    def run(command, **kwargs):
        return subprocess.run(list(map(str, command)), stdin=subprocess.DEVNULL, **kwargs)

    modules = affected_modules(root)
    for name, path in modules:
        obj = work/(name+'.o')
        scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' and name in {
            'sklearn_logistic_sag', 'sklearn_logistic_liblinear', 'sklearn_linear_model', 'sklearn_sgd_clone', 'sklearn_search_adapters'} else checked
        run([fc, *flags, *scoped, '-c', path, '-o', obj], check=True)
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
    jobs = [('kernel', 'compare_logistic_liblinear.py', 'reference_logistic_liblinear_driver', [])]
    for variant, options in [('l2', []), ('l1', ['--penalty', 'l1']), ('dual', ['--dual'])]:
        for kind, limit in [('estimators', ['--limit', '324']), ('cv', [])]:
            driver = 'reference_logistic_liblinear_'+('estimator' if kind == 'estimators' else 'cv')+'_driver'
            jobs.append((variant+'_'+kind, 'compare_logistic_liblinear_'+kind+'.py', driver,
                ['--scaling', '3', *limit, *options]))
    jobs += [
        ('retained_lbfgs', 'compare_logistic_lbfgs.py', 'reference_logistic_lbfgs_driver', []),
        ('retained_cg', 'compare_logistic_newton_cg.py', 'reference_logistic_newton_cg_driver', []),
        ('retained_wolfe', 'compare_logistic_cg_wolfe.py', 'reference_logistic_cg_wolfe_driver', []),
        ('retained_warm', 'compare_logistic_warm.py', 'reference_logistic_warm_driver', []),
        ('wide_memory', 'check_logistic_liblinear_memory.py', 'test_logistic_liblinear_wide', []),
    ]
    jobs.append(('sag_kernel', 'compare_logistic_sag.py', 'reference_logistic_sag_driver', []))
    for solver, penalty, options in [('sag','l2',[]),('saga','l2',[]),('saga','l1',[]),
            ('saga','elasticnet',['--ratio','.37']),('sag','none',[]),('saga','none',[])]:
        jobs.append((solver+'_'+penalty+'_base', 'compare_logistic_sag_estimators.py',
            'reference_logistic_sag_estimator_driver', ['--solver',solver,'--penalty',penalty,*options]))
    for solver,penalty in [('sag','l2'),('saga','l2'),('saga','l1')]:
        jobs.append((solver+'_'+penalty+'_cv', 'compare_logistic_sag_cv.py',
            'reference_logistic_sag_cv_driver', ['--solver',solver,'--penalty',penalty]))
    jobs.append(('saga_elastic_cv','compare_logistic_saga_elastic_cv.py','reference_logistic_sag_cv_driver',[]))
    for key, script, driver, options in jobs:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        p = run([sys.executable, root/'validation'/script, '--executable', binaries[driver]['path'], '--report', report, *options])
        nested = json.loads(report.read_text())
        if key == 'wide_memory':
            assert p.returncode == 0 and nested['passed']
        else:
            assert p.returncode == int(bool(nested['failures'])), (key, p.returncode)
        audits[key] = dict(path=str(report.resolve()), sha256=sha(report), failures=nested.get('failures', []))
    assert frozen == {p: sha(p) for p in frozen}, 'validation inputs changed during run'
    a.report.write_text(json.dumps(dict(profile=a.profile, versions=dict(sklearn=sklearn.__version__,
        numpy=numpy.__version__, scipy=scipy.__version__), inputs_sha256=frozen, binaries=binaries,
        objects_sha256={str(p): sha(p) for p in objects}, native=native, audits=audits,
        strict_parity=not any(item['failures'] for item in audits.values())), indent=2)+'\n')


if __name__ == '__main__':
    main()
