"""Validate shared KMeans++ norm and BLAS reduction order through fpm and two compilation profiles.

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
OUT = ROOT/'validation/results/seeding_rounding'
MODULES = ['sklearn_kmeans_seeding']
TESTS = ['test_kmeans_seeding_rounding','test_kmeans_seeding','test_kmeans_state','test_minibatch_state',
 'test_kmeans_pipeline','test_weighted_kmeans','test_elkan_kmeans','test_bisecting_kmeans',
 'test_sparse_bisecting_kmeans','test_minibatch_kmeans','test_sparse_minibatch_kmeans',
 'test_spectral_cluster_solvers','test_spectral_function','test_spectral_sparse',
 'test_kmeans_callback','test_minibatch_callback','test_bisecting_callback']



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    work = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='fsklearn-seeding-rounding-'))
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-seeding-rounding-')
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
    inputs += [ROOT/p for p in ['test/test_kmeans_seeding_rounding.f90',
        'validation/check_kmeans_seeding_rounding.py'] if ROOT/p not in inputs]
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
    code = (ROOT/'test/test_kmeans_seeding_rounding.f90').read_text()
    for module in ('sklearn_cluster','sklearn_standard_scaling'):
        code = code.replace('use '+module+',', 'use sklearn,')
    (consumer/'app/main.f90').write_text(code)
    (consumer/'fpm.toml').write_text('name="seeding-rounding-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    with (OUT/'package.log').open('w') as log:
        p = run([fpm, 'run', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe',
                 '--c-flag', '-std=c99 -Wall -Wextra -Werror', '--flag',
                 '-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow', '--link-flag',
                 '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'],
                cwd=consumer, stdout=log, stderr=subprocess.STDOUT)
    result['package_returncode'] = p.returncode
    save()
    assert p.returncode == 0 and 'KMeans seeding rounding native passed' in (OUT/'package.log').read_text()
    deps = work/'deps'
    deps.mkdir(exist_ok=True)
    archives = list((consumer/'build').rglob('libseeding-rounding-consumer.a'))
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
        current = dict(status='running', tests=[], references=[], interfaces={}, strict_failures=0)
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
                     '-static-libgfortran', '-Wl,--wrap=setlocale', '-Wl,--strip-debug', '-o', exe],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
                record(exe)
                return exe

            for test in TESTS:
                exe = compile_driver(ROOT/'test'/(test+'.f90'))
                p = run([exe], capture_output=True, text=True)
                current['tests'].append(dict(test=test, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
                save()
                assert p.returncode == 0, current['tests'][-1]
            for driver, validator, label in (
                ('reference_kmeans_seeding_driver','compare_kmeans_seeding.py','seeding'),
                ('reference_kmeans_state_driver','compare_kmeans_state.py','state'),
                ('reference_minibatch_state_driver','compare_minibatch_state.py','minibatch_state'),
                ('reference_weighted_kmeans_driver','compare_weighted_kmeans.py','lloyd'),
                ('reference_elkan_kmeans_driver','compare_elkan_kmeans.py','elkan'),
                ('reference_bisecting_driver','compare_bisecting_kmeans.py','bisecting'),
                ('reference_sparse_bisecting_driver','compare_sparse_bisecting_kmeans.py','sparse_bisecting'),
                ('reference_minibatch_driver','compare_minibatch_kmeans.py','minibatch'),
                ('reference_sparse_minibatch_driver','compare_sparse_minibatch_kmeans.py','sparse_minibatch'),
                ('reference_kmeans_pipeline_driver','compare_kmeans_pipeline.py','graphs'),
                ('reference_kmeans_nested_search_driver','compare_kmeans_nested_search.py','nested_search'),
                ('reference_kmeans_search_driver','compare_kmeans_search.py','standalone')):
                exe=compile_driver(ROOT/'app'/(driver+'.f90'))
                dest=OUT/(label+'_'+profile+'.json');extra=[];report_args=['--report',dest]
                if label in ['lloyd','elkan']:
                    cache=OUT/(label+'_reference_cache.json')
                    if not cache.exists():shutil.copy2(ROOT/'validation/results/kmeans_state'/(label+'_reference_cache.json'),cache)
                    extra=['--reference-cache',cache]
                if label in ['bisecting','minibatch']:
                    results=OUT/(label+'_'+profile);results.mkdir(exist_ok=True)
                    report_args=['--results-dir',results]
                p=run([sys.executable,ROOT/'validation'/validator,'--executable',exe,*report_args,*extra],capture_output=True,text=True)
                if label in ['bisecting','minibatch']:
                    source=results/('bisecting_kmeans.json' if label=='bisecting' else 'minibatch_kmeans.json')
                    if source.exists():shutil.copy2(source,dest)
                current['references'].append(dict(label=label,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,
                    report=str(dest),sha256=sha(dest) if dest.exists() else None))
                save();print(profile,label,p.returncode,p.stdout,p.stderr[-2500:],flush=True)
                assert p.returncode==0 and dest.exists(),current['references'][-1]
                data=json.loads(dest.read_text())
                assert not data.get('failures',[]) and not data.get('differences',[]),label
                if label=='seeding':assert data['fixtures']==3175 and len(data['rejections'])==40
                if label=='nested_search':assert data['cases']==720
        current['status'] = 'complete_with_retained_failures' if current['strict_failures'] else 'complete'
        save()
        print(profile, current['status'], flush=True)
    assert frozen == {p: sha(p) for p in frozen}, 'frozen numerical input changed'
    result['status'] = 'complete_with_retained_failures' if any(
        v['strict_failures'] for v in result['profiles'].values()) else 'complete'
    save()
    print('Validation:', result['status'], flush=True)


if __name__ == '__main__':
    main()
