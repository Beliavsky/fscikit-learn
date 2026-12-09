"""Validate shared GaussianMixture precision/probability numerics.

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
OUT = ROOT/'validation/results/gaussian_shared_numerics'
MODULES = ['sklearn_mixture_precision','sklearn_mixture']
TESTS = ['test_gaussian_shared_numerics','test_mixture_precision','test_bayesian_logprob','test_bayesian_logdet','test_bayesian_priors','test_bayesian_covariance','test_bayesian_tied_moments','test_mixture_digamma','test_mixture_logprob','test_mixture_special','test_mixture_svd','test_mixture_state','test_bayesian_state','test_mixture','test_mixture_extended',
 'test_bayesian_mixture','test_mixture_search','test_mixture_pipeline','test_target_free_search',
 'test_frozen','test_pipeline','test_search']



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    work = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix='fsklearn-gaussian-shared-numerics-'))
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gaussian-shared-numerics-')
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
    inputs += [ROOT/p for p in ['test/test_gaussian_shared_numerics.f90',
        'validation/check_gaussian_shared_numerics.py'] if ROOT/p not in inputs]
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
    code = (ROOT/'test/test_mixture_state.f90').read_text()
    for module in ('sklearn_mixture',):
        code = code.replace('use '+module+',', 'use sklearn,')
    (consumer/'app/main.f90').write_text(code)
    (consumer/'fpm.toml').write_text('name="gaussian-shared-numerics-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    with (OUT/'package.log').open('w') as log:
        p = run([fpm, 'run', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe',
                 '--c-flag', '-std=c99 -Wall -Wextra -Werror', '--flag',
                 '-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow', '--link-flag',
                 '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'],
                cwd=consumer, stdout=log, stderr=subprocess.STDOUT)
    result['package_returncode'] = p.returncode
    save()
    assert p.returncode == 0 and 'mixture mutable state native passed' in (OUT/'package.log').read_text()
    deps = work/'deps'
    deps.mkdir(exist_ok=True)
    archives = list((consumer/'build').rglob('libgaussian-shared-numerics-consumer.a'))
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
                ('reference_mixture_state_driver','compare_mixture_state.py','gaussian_state'),
                ('reference_mixture_extended_driver','compare_mixture_extended.py','integer'),
                ('reference_mixture_precision_driver','compare_mixture_precision.py','factor'),
                ('reference_bayesian_logprob_driver','compare_bayesian_logprob.py','logprob'),
                ('reference_bayesian_logdet_driver','compare_bayesian_logdet.py','logdet'),
                ('reference_bayesian_priors_driver','compare_bayesian_priors.py','priors'),
                ('reference_bayesian_covariance_driver','compare_bayesian_covariance.py','covariance'),
                ('reference_bayesian_tied_moments_driver','compare_bayesian_tied_moments.py','moments'),
                ('reference_bayesian_statistics_driver','compare_bayesian_statistics.py','statistics'),
                ('reference_mixture_pipeline_driver','compare_mixture_pipeline.py','graphs'),
                ('reference_mixture_pipeline_search_driver','compare_mixture_pipeline_search.py','nested_search'),
                ('reference_mixture_search_driver','compare_mixture_search.py','standalone_search'),
                ('reference_bayesian_state_driver','compare_bayesian_state.py','state'),
                ('reference_bayesian_mixture_driver','compare_bayesian_mixture.py','bayesian_regression')):
                exe = compile_driver(ROOT/'app'/(driver+'.f90'))
                dest = OUT/(label+'_'+profile+'.json')
                extra = ['--record-differences'] if label=='integer' else []
                report_args = [] if label=='bayesian_regression' else ['--report',dest]
                dest.unlink(missing_ok=True)
                p = run([sys.executable, ROOT/'validation'/validator, '--executable', exe, *report_args, *extra],
                        capture_output=True, text=True)
                if label=='bayesian_regression':
                    shutil.copy2(ROOT/'validation/results/bayesian_mixture.json',dest)
                current['references'].append(dict(label=label, returncode=p.returncode, stdout=p.stdout,
                    stderr=p.stderr, report=str(dest), sha256=sha(dest) if dest.exists() else None))
                save()
                print(profile, label, p.returncode, p.stdout, p.stderr[-2500:], flush=True)
                assert dest.exists(), current['references'][-1]
                data=json.loads(dest.read_text())
                if label=='factor':
                    assert data['cases']==81 and p.returncode==bool(data['failures'])
                    current['strict_failures']+=len(data['failures'])
                elif label in ['logprob','logdet','priors','covariance','moments','statistics']:
                    assert p.returncode==0 and not data['failures'],current['references'][-1]
                elif label in ['graphs','nested_search','standalone_search']:
                    assert p.returncode == bool(data['failures'])
                    current['strict_failures']+=len(data['failures'])
                elif label=='integer':
                    assert p.returncode==0 and data['configurations']==2976
                    current['strict_failures']+=data['failed_comparison_groups']
                elif label in ['state','gaussian_state']:
                    assert data['cases']==(1536 if label=='state'else 1280)
                    assert not any(f['field'].startswith('state_') for f in data['failures']), 'RNG advancement differs'
                    assert p.returncode == bool(data['failures'])
                    current['strict_failures'] += len(data['failures'])
                elif label=='bayesian_regression':
                    assert p.returncode==0 and all(c['passed'] for c in data['checks'])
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
