"""Build a fresh checked bagging_streams consumer."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile, shutil, stat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/bagging_streams'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
TESTS = ['test_bagging_streams','test_bagging','test_bagging_joint','test_bagging_multioutput','test_sparse_bagging','test_bagging_responses','test_bagging_composition','test_bagging_boosting','test_legacy_rng']
DRIVERS = ['reference_bagging_streams','reference_bagging_driver','reference_bagging_prior']
BASELINE = '44b96235'
source = lambda name: ROOT/('app' if name in DRIVERS else 'test')/(('reference_bagging_driver' if name=='reference_bagging_prior' else name)+'.f90')
FLAGS = '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(workspace=None):
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(workspace).resolve() if workspace else Path(tempfile.mkdtemp(prefix='fsklearn-bagging-streams-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bagging-streams-')
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, FC.with_name('gcc.exe'), FPM, Path(__file__), ROOT/'validation/windows_locale_copy.c']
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
    prior=subprocess.run(['git','show',BASELINE+':src/sklearn_bagging.f90'],cwd=ROOT,capture_output=True,check=True).stdout
    report['baseline']=dict(commit=BASELINE,module_sha256=hashlib.sha256(prior).hexdigest())
    save()
    shim = work/'windows_locale_copy.o'
    run([FC.with_name('gcc.exe'), '-std=c99', '-Wall', '-Wextra', '-Werror', '-c', ROOT/'validation/windows_locale_copy.c', '-o', shim], 'locale_shim')
    manifest = 'name="bagging-streams-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS+DRIVERS:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        driver=source(name).read_bytes()
        if name=='reference_bagging_prior':
            previous=prior.replace(b'module sklearn_bagging',b'module sklearn_bagging_prior')
            (folder/'previous.f90').write_bytes(previous)
            driver=driver.replace(b'  use sklearn',b'  use sklearn, hidden_classifier=>bagging_classifier, hidden_regressor=>bagging_regressor',1)
            marker=b'  use sklearn_base_dispatch'
            driver=driver.replace(marker,b'  use sklearn_bagging_prior,only:bagging_classifier,bagging_regressor\n'+marker,1)
            report['baseline'].update(renamed_module_sha256=hashlib.sha256(previous).hexdigest(),driver_sha256=hashlib.sha256(driver).hexdigest())
        (folder/'main.f90').write_bytes(driver)
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    print('Building fresh checked bagging_streams fpm consumer', flush=True)
    run([FPM, 'build', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe', '--c-flag', '-std=c99 -Wall -Wextra -Werror',
         '--flag', FLAGS, '--link-flag', '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'], 'package')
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
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bagging-streams-')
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
