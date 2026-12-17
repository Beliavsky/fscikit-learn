"""Build a fresh checked forest_oob_order consumer."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile, shutil, stat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/forest_oob_order'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
TESTS = ['test_forest_streams','test_classification_forests','test_regression_forests','test_joint_class_forests','test_joint_forests','test_forest_warm_start','test_sparse_forest_fit','test_ransac_forests','test_forest_missing','test_forest_fractional_samples','test_forest_monotonic']
DRIVERS = ['reference_forest_rng_decode','reference_forest_oob_order','reference_forest_streams','reference_warm_joint_class_forest_driver','reference_warm_joint_forest_driver']
source = lambda name: ROOT/('validation' if name in ['reference_forest_oob_order','reference_forest_rng_decode'] else 'app' if name in DRIVERS else 'test')/(name+'.f90')
FLAGS = '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(workspace=None):
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(workspace).resolve() if workspace else Path(tempfile.mkdtemp(prefix='fsklearn-forest-oob-order-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-forest-oob-order-')
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, FC.with_name('gcc.exe'), FPM, Path(__file__), ROOT/'validation/windows_locale_copy.c', ROOT/'validation/forest_rng_error_hook.c']
    inputs += [source(name) for name in TESTS+DRIVERS]
    inputs += [ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'LICENSES/scikit-learn-COPYING']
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
    error_hook = work/'forest_rng_error_hook.o'
    run([FC.with_name('gcc.exe'), '-std=c99', '-Wall', '-Wextra', '-Werror', '-c', ROOT/'validation/forest_rng_error_hook.c', '-o', error_hook], 'error_hook')
    manifest = 'name="forest-oob-order-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS+DRIVERS:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        (folder/'main.f90').write_bytes(source(name).read_bytes())
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    print('Building fresh checked forest_oob_order fpm consumer', flush=True)
    run([FPM, 'build', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe', '--c-flag', '-std=c99 -Wall -Wextra -Werror',
         '--flag', FLAGS, '--link-flag', '-static-libgfortran '+shim.as_posix()+' '+error_hook.as_posix()+' -Wl,--wrap=_gfortran_error_stop_numeric -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'], 'package')
    for name in TESTS+DRIVERS:
        paths = list((consumer/'build').rglob(name+'.exe')); assert len(paths) == 1, (name, paths)
        exe = paths[0]; report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size)
        if name in TESTS:
            run([exe], name); report['tests'].append(name)
        save()
    assert all(sha(p) == h for p, h in report['inputs'].items())
    # Keep checked executables outside Temp, then release all compiler intermediates.
    destination=OUT/'checked_binaries';destination.mkdir(exist_ok=False)
    assert destination.resolve().parent==OUT.resolve() and not destination.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    binaries={}
    for name,meta in report['binaries'].items():
        previous=Path(name);target=destination/previous.name;assert not target.exists()
        previous.replace(target);assert sha(target)==meta['sha256'];binaries[str(target)]=meta
    report['binaries']=binaries
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-forest-oob-order-')
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            item=Path(base)/name;info=item.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            if item.is_file():count+=1;total+=info.st_size
    digest=sha(shim);shutil.rmtree(work)
    report['workspace_cleanup']=dict(removed=not work.exists(),files=count,logical_bytes=total)
    report.update(status='passed', locale_shim_sha256=digest); save()
    print(f'Checked public consumer: {len(TESTS)} suites and {len(report["guards"])} guards PASS', flush=True)
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path)
    build(parser.parse_args().workspace)
