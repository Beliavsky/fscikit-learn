"""Build a fresh checked public consumer for calibration fold plans."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/sgd_defaults'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
TESTS = ['test_sgd_defaults', 'test_sgd', 'test_sgd_classifier', 'test_sgd_fit', 'test_sgd_csr', 'test_sgd_clone', 'test_sgd_regularization', 'test_sgd_weights', 'test_sgd_validation', 'test_sgd_average_controls', 'test_sgd_average_bias', 'test_incremental_curves', 'test_multiclass', 'test_multioutput', 'test_sparse_multiclass', 'test_sparse_multioutput', 'test_sparse_chains', 'test_sparse_model_fit', 'test_sparse_model_partial', 'test_sparse_model_matrix', 'test_matrix_responses', 'test_recursive_general', 'test_model_selection_features', 'test_pipeline_classification', 'test_calibrated', 'test_calibration_plans', 'test_perceptron_controls', 'test_perceptron_search']
FLAGS = '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(workspace=None):
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(workspace).resolve() if workspace else Path(tempfile.mkdtemp(prefix='fsklearn-sgd-defaults-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-sgd-defaults-')
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, FC.with_name('gcc.exe'), FPM, Path(__file__), ROOT/'validation/windows_locale_copy.c']
    inputs += [ROOT/'test'/(name+'.f90') for name in TESTS]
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
    manifest = 'name="sgd-defaults-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        (folder/'main.f90').write_bytes((ROOT/'test'/(name+'.f90')).read_bytes())
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    print('Building fresh checked sgd-defaults fpm consumer', flush=True)
    run([FPM, 'build', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe', '--c-flag', '-std=c99 -Wall -Wextra -Werror',
         '--flag', FLAGS, '--link-flag', '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'], 'package')
    for name in TESTS:
        paths = list((consumer/'build').rglob(name+'.exe')); assert len(paths) == 1, (name, paths)
        exe = paths[0]; report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size)
        run([exe], name); report['tests'].append(name); save()
    guards = {name:'SGD eta0 must be positive' for name in ['constant','invscaling','adaptive']}
    exe=next(p for p in map(Path,report['binaries']) if p.stem==TESTS[0])
    for case,message in guards.items():
        process=subprocess.run([str(exe),case],env=env,capture_output=True,text=True)
        text=process.stdout+process.stderr;(OUT/(case+'.log')).write_text(text)
        assert process.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text,(case,text)
        report['guards'].append(case);save()
    assert all(sha(p) == h for p, h in report['inputs'].items())
    report.update(status='passed', locale_shim_sha256=sha(shim)); save()
    print(f'Checked public consumer: {len(TESTS)} suites and three guards PASS', flush=True)
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path)
    build(parser.parse_args().workspace)
