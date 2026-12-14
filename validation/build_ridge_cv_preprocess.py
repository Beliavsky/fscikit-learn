"""Build a fresh checked ridge_cv_preprocess consumer."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/ridge_cv_preprocess'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
TESTS = ['test_ridge_preprocess','test_ridge_sparse_moments','test_symmetric_eigh','test_ridge_cv_evr','test_ridge_cv_economy','test_ridge_cv_gcv_mode','test_ridge_cv_weights','test_ridge_cv_scoring','test_ridge_cv_results','test_ridge_cv_matrix','test_ridge_cv_per_target','test_ridge_cv_csc','test_ridge_cv_sparse','test_selection','test_stacking','test_ridge_estimator_solvers']
DRIVERS = ['reference_ridge_preprocess','reference_ridge_sparse_moments','reference_ridge_cv_evr','ridge_cv_evr_memory_probe','reference_ridge_cv_gcv_mode_driver','reference_ridge_cv_weights_driver','reference_ridge_cv_scoring_driver','reference_ridge_cv_results_driver']
source = lambda name: ROOT/('app' if name in DRIVERS else 'test')/(name+'.f90')
FLAGS = '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(workspace=None):
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(workspace).resolve() if workspace else Path(tempfile.mkdtemp(prefix='fsklearn-ridge-cv-preprocess-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ridge-cv-preprocess-')
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, FC.with_name('gcc.exe'), FPM, Path(__file__), ROOT/'validation/windows_locale_copy.c']
    inputs += [source(name) for name in TESTS+DRIVERS]
    inputs += [ROOT/'validation/import_eigh_lapack.py',ROOT/'validation/import_svd_lapack.py',ROOT/'vendor/lapack-svd/EIGH-PROVENANCE.json',ROOT/'vendor/lapack-svd/LICENSE',ROOT/'vendor/lapack-svd/README.fscikit.md',ROOT/'THIRD_PARTY_NOTICES.md']
    report = dict(status='running', workspace=str(work), inputs={str(p):sha(p) for p in inputs}, binaries={}, tests=[], guards=[])
    def save():
        (OUT/'package_report.json').write_text(json.dumps(report, indent=2)+'\n')
    def run(args, label):
        with (OUT/(label+'.log')).open('w') as log:
            process = subprocess.run(list(map(str, args)), cwd=consumer, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            report.update(status='failed', failure_log=str(OUT/(label+'.log'))); save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
    save()
    shim = work/'windows_locale_copy.o'
    run([FC.with_name('gcc.exe'), '-std=c99', '-Wall', '-Wextra', '-Werror', '-c', ROOT/'validation/windows_locale_copy.c', '-o', shim], 'locale_shim')
    manifest = 'name="ridge-cv-preprocess-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS+DRIVERS:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        (folder/'main.f90').write_bytes(source(name).read_bytes())
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    print('Building fresh checked ridge_cv_preprocess fpm consumer', flush=True)
    run([FPM, 'build', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe', '--c-flag', '-std=c99 -Wall -Wextra -Werror',
         '--flag', FLAGS, '--link-flag', '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'], 'package')
    for name in TESTS+DRIVERS:
        paths = list((consumer/'build').rglob(name+'.exe')); assert len(paths) == 1, (name, paths)
        exe = paths[0]; report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size)
        if name in TESTS:
            run([exe], name); report['tests'].append(name)
        save()
    # Compile the pre-change estimator module against the same checked dependencies.
    baseline = work/'baseline'; baseline.mkdir(exist_ok=True)
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    original = subprocess.check_output(['git','show',commit+':src/sklearn_sparse_ridge_cv.f90'],cwd=ROOT)
    old = baseline/'sklearn_sparse_ridge_cv.f90'; old.write_bytes(original)
    mods = sorted({p.parent for p in (consumer/'build').rglob('*.mod')})
    archives = sorted((consumer/'build').rglob('*.a')); assert archives
    includes = ['-I'+str(baseline),*['-I'+str(p) for p in mods]]
    module_object = baseline/'kernel.o'
    run([FC,*FLAGS.split(),'-fimplicit-none','-Werror=implicit-interface','-J'+str(baseline),*includes,'-c',old,'-o',module_object],'baseline_module')
    baseline_binaries = {}
    for name in ['reference_ridge_cv_evr','reference_ridge_cv_gcv_mode_driver','reference_ridge_cv_weights_driver','reference_ridge_cv_scoring_driver','reference_ridge_cv_results_driver']:
        obj = baseline/(name+'.o'); exe = baseline/(name+'.exe')
        run([FC,*FLAGS.split(),'-J'+str(baseline),*includes,'-c',source(name),'-o',obj],name+'_baseline_compile')
        run([FC,*FLAGS.split(),obj,module_object,*archives,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],name+'_baseline_link')
        baseline_binaries[str(exe)] = dict(sha256=sha(exe),bytes=exe.stat().st_size)
    report['baseline'] = dict(commit=commit,source_sha256=sha(old),binaries=baseline_binaries)
    assert all(sha(p) == h for p, h in report['inputs'].items())
    report.update(status='passed', locale_shim_sha256=sha(shim)); save()
    print(f'Checked public consumer: {len(TESTS)} suites and {len(report["guards"])} guards PASS', flush=True)
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path)
    build(parser.parse_args().workspace)
