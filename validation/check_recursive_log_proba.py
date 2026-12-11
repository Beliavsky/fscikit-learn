"""Fresh fpm validation with durable evidence and automatic temporary-build cleanup."""
from pathlib import Path
import argparse, hashlib, json, os, stat, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/recursive_log_proba'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
GCC = FC.with_name('gcc.exe')
SHIM_SOURCE = ROOT/'validation/windows_locale_copy.c'
TESTS = ['test_recursive_log_proba', 'test_recursive_cv', 'test_recursive_general',
         'test_recursive_weights', 'test_recursive_composition']
DRIVER = 'reference_recursive_log_proba_driver'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, help='Resume an existing workspace after a terminal failed build')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    work = args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix='fsklearn-recursive-log-proba-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-recursive-log-proba-')
    if args.workspace:
        previous = json.loads((OUT/'build_report.json').read_text())
        assert previous['workspace'] == str(work) and previous['status'] == 'failed'
    report = dict(status='running', workspace=str(work), inputs={}, profiles={}, binaries={})
    def save():
        (OUT/'build_report.json').write_text(json.dumps(report, indent=2)+'\n')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, GCC, FPM, SHIM_SOURCE, Path(__file__),
               ROOT/'validation/compare_recursive_log_proba.py', ROOT/'app'/(DRIVER+'.f90')]
    inputs += [ROOT/'test'/(name+'.f90') for name in TESTS]
    report['inputs'] = {str(p): sha(p) for p in inputs}; save()
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    manifest = 'name="recursive-log-proba-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS+[DRIVER]:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        source = ROOT/('test' if name in TESTS else 'app')/(name+'.f90')
        (folder/'main.f90').write_bytes(source.read_bytes())
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    def run(args, label, cwd=consumer):
        with (OUT/(label+'.log')).open('w') as log:
            process = subprocess.run(list(map(str, args)), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            report.update(status='failed', failure_log=str(OUT/(label+'.log'))); save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-3000:])
    shim = work/'windows_locale_copy.o'
    run([GCC, '-std=c99', '-Wall', '-Wextra', '-Werror', '-c', SHIM_SOURCE, '-o', shim], 'locale_shim')
    report['locale_shim_sha256'] = sha(shim); save()
    for profile in ['debug', 'release']:
        print('Building fresh fpm '+profile+' consumer', flush=True)
        run([FPM, 'build', '--profile', profile, '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe',
             '--c-flag', '-std=c99 -Wall -Wextra -Werror', '--flag',
             '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow',
             '--link-flag', '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug',
             '--jobs', '4'], profile+'_fpm')
        current = dict(status='running', tests=[], guards=[]); report['profiles'][profile] = current
        binaries = {}
        for name in TESTS+[DRIVER]:
            candidates = list((consumer/'build').rglob(name+'.exe'))
            # fpm keeps both profiles in different hashed directories.
            paths = sorted(candidates, key=lambda p:p.stat().st_mtime_ns, reverse=True)
            assert paths, name
            exe = paths[0]; binaries[name] = exe
            report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size)
            if name in TESTS:
                run([exe], profile+'_'+name); current['tests'].append(name); save()
        for case, message in dict(unfitted='RFE has no fitted classifier', regression='RFE has no fitted classifier',
                                  unsupported='classifier lacks requested response method', bad_shape='RFE feature count mismatch').items():
            process = subprocess.run([str(binaries[TESTS[0]]), case], env=env, capture_output=True, text=True)
            text = process.stdout+process.stderr; (OUT/(profile+'_guard_'+case+'.log')).write_text(text)
            assert process.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text, (case, text)
            current['guards'].append(case); save()
        command = [sys.executable, ROOT/'validation/compare_recursive_log_proba.py', '--executable', binaries[DRIVER],
                   '--results-dir', OUT/profile]
        if profile == 'release':
            command += ['--reference-cache', OUT/'debug/report.json']
        run(command, profile+'_reference', ROOT)
        reference = json.loads((OUT/profile/'report.json').read_text())
        assert reference['status'] == 'passed' and len(reference['cases']) == 112
        if profile == 'debug':
            altered = json.loads((OUT/'debug/report.json').read_text())
            altered['cases'][0]['input_sha256'] = '0'*64
            bad_cache = OUT/'altered_cache.json'
            bad_cache.write_text(json.dumps(altered))
            negative = subprocess.run([sys.executable, str(ROOT/'validation/compare_recursive_log_proba.py'),
                                      '--executable', str(binaries[DRIVER]), '--results-dir', str(OUT/'cache_guard'),
                                      '--reference-cache', str(bad_cache)], env=env, capture_output=True, text=True)
            diagnostic = negative.stdout+negative.stderr
            (OUT/'cache_guard.log').write_text(diagnostic)
            assert negative.returncode and 'cache input mismatch' in diagnostic
            assert not list((OUT/'cache_guard').glob('*_actual.txt'))
            current['cache_negative_control'] = 'altered fixture hash rejected before native execution'
        current.update(status='passed', reference_sha256=sha(OUT/profile/'report.json')); save()
        print(profile+': five native suites, four guards and 112 raw cases PASS', flush=True)
    assert all(sha(p) == h for p, h in report['inputs'].items())
    evidence = [p for p in OUT.rglob('*') if p.is_file() and p.name != 'build_report.json']
    report['evidence'] = {str(p):sha(p) for p in evidence}
    assert all(sha(p) == item['sha256'] for p, item in report['binaries'].items())
    # Only the exact workspace created above is deleted; all comparison evidence
    # was written outside it. Reject reparse points before recursive deletion.
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-recursive-log-proba-')
    files = list(work.rglob('*'))
    for p in [work, *work.parents, *files]:
        assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, str(p)
    removed = sum(p.stat().st_size for p in files if p.is_file())
    literal = str(work).replace("'", "''")
    subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command',
                    "Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"], check=True)
    assert not work.exists()
    assert all(sha(p) == h for p, h in report['evidence'].items())
    report.update(status='passed', workspace_removed=True, removed_logical_bytes=removed,
                  post_cleanup_evidence_hash_audit='passed'); save()
    print('Temporary build workspace removed; retained evidence hashes PASS', flush=True)

if __name__ == '__main__':
    main()
