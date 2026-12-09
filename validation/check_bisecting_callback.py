"""Validate BisectingKMeans callable initializers through fpm and two compilation profiles.

Pass an existing owned workspace to reuse its fpm compilation cache. Every
tracked numerical input is frozen, and dependency interfaces are checked.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/bisecting_callback'
MODULES = ['sklearn_bisecting_kmeans']
TESTS = ['test_bisecting_callback','test_bisecting_kmeans','test_sparse_bisecting_kmeans',
         'test_kmeans_state','test_weighted_kmeans','test_elkan_kmeans','test_kmeans_callback',
         'test_minibatch_callback','test_spectral_sparse','test_affinity_state']
GUARDS=['dense_shape','dense_width','dense_nonfinite','csr_shape','csr_width','csr_nonfinite',
        'dense_missing','csr_missing']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    work = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='fsklearn-bisecting-callback-'))
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bisecting-callback-')
    (OUT/'workspace.txt').write_text(str(work)+'\n')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    fpm = ROOT/'validation/tools/fpm-0.14.0.exe'
    shim = ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
    env = dict(os.environ, PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    inputs = [fc, fpm, shim]
    tracked = subprocess.run(['git','ls-files'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    inputs += [ROOT/p for p in tracked if (p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
        or p.startswith('validation/') and p.endswith('.py') or p in ['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md'])]
    inputs += [ROOT/p for p in ['test/test_bisecting_callback.f90','app/reference_bisecting_callback_driver.f90',
        'validation/check_bisecting_callback.py','validation/compare_bisecting_callback.py'] if ROOT/p not in inputs]
    frozen = {str(p.resolve()): sha(p) for p in inputs}
    result = dict(status='running', workspace=str(work), inputs=frozen, commands=[], artifacts={}, binaries={}, profiles={})

    def save():
        (OUT/'report.json').write_text(json.dumps(result, indent=2)+'\n')

    def run(command, **kwargs):
        command = list(map(str, command))
        result['commands'].append(command)
        save()
        if 'input' not in kwargs:
            kwargs.setdefault('stdin', subprocess.DEVNULL)
        return subprocess.run(command, env=env, **kwargs)

    def record(path):
        result['binaries'][str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
        save()

    consumer = work/'consumer'
    (consumer/'app').mkdir(parents=True, exist_ok=True)
    code = (ROOT/'test/test_bisecting_callback.f90').read_text()
    for module in ('sklearn_cluster',):
        code = code.replace('use '+module+',', 'use sklearn,')
    (consumer/'app/main.f90').write_text(code)
    (consumer/'fpm.toml').write_text('name="bisecting-callback-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    with (OUT/'package.log').open('w') as log:
        p = run([fpm, 'run', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe',
                 '--c-flag', '-std=c99 -Wall -Wextra -Werror', '--flag',
                 '-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow', '--link-flag',
                 '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale', '--jobs', '4'],
                cwd=consumer, stdout=log, stderr=subprocess.STDOUT)
    result['package_returncode'] = p.returncode
    save()
    assert p.returncode == 0 and 'Bisecting callable initializer native passed' in (OUT/'package.log').read_text()
    deps = work/'deps'
    deps.mkdir(exist_ok=True)
    archives = list((consumer/'build').rglob('libbisecting-callback-consumer.a'))
    assert len(archives) == 1
    for path, name in [(archives[0], 'dependency.a'), (shim, 'windows_locale_copy.o')] + [
            (p, p.name) for p in (consumer/'build').rglob('*.mod')]:
        target = deps/name
        shutil.copy2(path, target)
        result['artifacts'][str(target)] = sha(target)
    for p in (consumer/'build').rglob('*.exe'):
        record(p)
    print('fpm facade consumer PASS', flush=True)
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    for profile in ('checked', 'optimized'):
        folder = work/profile
        folder.mkdir(exist_ok=True)
        flags = ['-pipe', '-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface',
                 '-ffree-form', '-I'+str(folder), '-I'+str(deps), '-J'+str(folder)]
        current = dict(status='running', tests=[], references=[], interfaces={}, strict_failures=0, documented_source_deviations=0)
        result['profiles'][profile] = current
        objects = []
        with (OUT/(profile+'.log')).open('w') as log:
            for module in MODULES:
                obj = folder/(module+'.o')
                run([fc, *flags, *(['-O3'] if profile == 'optimized' else checked), '-c',
                     ROOT/'src'/(module+'.f90'), '-o', obj], stdout=log, stderr=subprocess.STDOUT, check=True)
                assert sha(folder/(module+'.mod')) == sha(deps/(module+'.mod')), module
                current['interfaces'][module] = sha(folder/(module+'.mod'))
                objects.append(obj)

            def compile_driver(source):
                exe = folder/(source.stem+'.exe')
                run([fc, *flags, *checked, source, *objects, deps/'dependency.a', deps/'windows_locale_copy.o',
                     '-static-libgfortran', '-Wl,--wrap=setlocale', '-o', exe],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
                record(exe)
                return exe

            for test in TESTS:
                exe = compile_driver(ROOT/'test'/(test+'.f90'))
                p = run([exe], capture_output=True, text=True)
                current['tests'].append(dict(test=test, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
                save()
                assert p.returncode == 0, current['tests'][-1]
            current['guards']=[]
            for action in GUARDS:
                p=run([folder/'test_bisecting_callback.exe',action],capture_output=True,text=True)
                current['guards'].append(dict(action=action,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
                save()
                assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'unexpectedly accepted' not in p.stdout
                assert 'Fortran runtime error' not in p.stderr
            for driver, validator, label in (
                ('reference_bisecting_callback_driver','compare_bisecting_callback.py','callback'),
                ('reference_kmeans_state_driver','compare_kmeans_state.py','state'),
                ('reference_bisecting_driver','compare_bisecting_kmeans.py','dense'),
                ('reference_sparse_bisecting_driver','compare_sparse_bisecting_kmeans.py','sparse')):
                exe = compile_driver(ROOT/'app'/(driver+'.f90'))
                dest = OUT/(label+'_'+profile+'.json')
                report_args=['--report',dest]
                if label=='dense':
                    results=OUT/('dense_'+profile);results.mkdir(exist_ok=True)
                    report_args=['--results-dir',results]
                p = run([sys.executable, ROOT/'validation'/validator, '--executable', exe, *report_args],
                        capture_output=True, text=True)
                if label=='dense':shutil.copy2(results/'bisecting_kmeans.json',dest)
                current['references'].append(dict(label=label, returncode=p.returncode, stdout=p.stdout,
                    stderr=p.stderr, report=str(dest), sha256=sha(dest) if dest.exists() else None))
                save()
                print(profile, label, p.returncode, p.stdout, p.stderr[-2500:], flush=True)
                assert dest.exists(), current['references'][-1]
                data=json.loads(dest.read_text())
                if label in ['callback','state']:
                    assert data['cases']==(1152 if label=='callback' else 896)
                    if label=='callback':
                        assert len(data['unmodified_source_outcome_mismatches'])==384
                        current['documented_source_deviations']=384
                    current['strict_failures']+=len(data['failures'])
                else:assert p.returncode==0,current['references'][-1]
        current['status'] = 'complete_with_retained_failures' if current['strict_failures'] else 'complete_with_documented_deviations'
        save()
        print(profile, current['status'], flush=True)
    assert frozen == {p: sha(p) for p in frozen}, 'frozen numerical input changed'
    result['status'] = 'complete_with_retained_failures' if any(
        v['strict_failures'] for v in result['profiles'].values()) else 'complete_with_documented_deviations'
    save()
    print('Validation:', result['status'], flush=True)


if __name__ == '__main__':
    main()
