"""Check storage-aware Pipeline against a frozen actual-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    deps = root/'validation/results/pipeline_mixed/deps_fresh'
    work = a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-pipeline-mixed-')
    work.mkdir(exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = ['sklearn_feature_storage', 'sklearn_transformer_protocol', 'sklearn_sparse_base_dispatch',
               'sklearn_matrix_regression', 'sklearn_matrix_classification', 'sklearn_feature_composition', 'sklearn_pipeline', 'sklearn']
    tests = ['test_pipeline_mixed', 'test_pipeline', 'test_frozen', 'test_column_mixed', 'test_union_mixed',
             'test_column_transformer', 'test_feature_union', 'test_function_mixed', 'test_transformed_target']
    helpers = ['reference_transform_functions', 'reference_composition_models', 'reference_pipeline_models']
    drivers = ['reference_pipeline_mixed_driver', 'reference_pipeline_driver', 'reference_column_mixed_driver',
               'reference_union_mixed_driver', 'reference_composition_driver', 'reference_transformed_target_driver']
    examples = ['pipeline_mixed', 'column_mixed', 'union_mixed']
    files = [*root.glob('src/*.f90'), *root.glob('validation/*.py'), *deps.iterdir(),
             *[root/'app'/(n+'.f90') for n in helpers+drivers],
             *[root/'test'/(n+'.f90') for n in tests], *[root/'example'/(n+'.f90') for n in examples],
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', fc, Path(sys.executable)]
    frozen = {str(p.resolve()): sha(p) for p in files if p.is_file()}
    result = dict(profile=a.profile, status='running', inputs_sha256=frozen, objects_sha256={}, binaries={}, native=[], audits={})
    def save(): a.report.write_text(json.dumps(result, indent=2)+'\n')
    def run(cmd, **kw): return subprocess.run(list(map(str, cmd)), stdin=subprocess.DEVNULL, **kw)
    flags = ['-ffree-line-length-none', '-fimplicit-none', '-Werror=implicit-interface', '-ffree-form',
             '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    objects = []; save()
    for folder, names in [('src', modules), ('app', helpers)]:
        for name in names:
            obj = work/(name+'.o')
            options = ['-O3', '-funroll-loops'] if folder == 'src' and a.profile == 'optimized' else checked
            run([fc, *flags, *options, '-c', root/folder/(name+'.f90'), '-o', obj], check=True)
            objects.append(obj); result['objects_sha256'][str(obj)] = sha(obj); save()
    for folder, names in [('test', tests), ('example', examples), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            run([fc, *flags, *checked, root/folder/(name+'.f90'), *objects, deps/'dependency.a',
                 deps/'windows_locale_copy.o', '-static-libgfortran', '-Wl,--wrap=setlocale', '-o', exe], check=True)
            result['binaries'][name] = dict(path=str(exe), sha256=sha(exe), bytes=exe.stat().st_size); save()
            if folder != 'app':
                p = run([exe], capture_output=True, text=True)
                result['native'].append(dict(program=name, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)); save()
                print(a.profile, name, p.returncode, flush=True); assert p.returncode == 0, result['native'][-1]
    result['guards'] = []
    for mode, expected in {'unfitted': 'Pipeline is not fitted',
                           'unsupported': 'Pipeline final classifier has no native CSR fit bridge',
                           'intermediate': 'Pipeline step must support transform',
                           'legacy_fit': 'Pipeline sparse result requires fit_transform_mixed',
                           'legacy_query': 'Pipeline sparse result requires a mixed storage method'}.items():
        p = run([result['binaries']['test_pipeline_mixed']['path'], mode], capture_output=True, text=True)
        record = dict(mode=mode, expected=expected, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
        result['guards'].append(record); save()
        assert p.returncode and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error']), record
    report = a.report.with_name(a.report.stem+'_memory.json')
    p = run([sys.executable, root/'validation/check_pipeline_mixed_memory.py', '--executable',
             result['binaries']['test_pipeline_mixed']['path'], '--report', report])
    assert p.returncode == 0
    result['memory'] = dict(path=str(report.resolve()), sha256=sha(report)); save()
    suites = [('pipeline_mixed', 'compare_pipeline_mixed.py', drivers[0], False),
              ('pipeline', 'compare_pipeline.py', drivers[1], True),
              ('column_mixed', 'compare_column_mixed.py', drivers[2], False),
              ('union_mixed', 'compare_union_mixed.py', drivers[3], False),
              ('target', 'compare_transformed_target.py', drivers[5], True)]
    for key, script, driver, legacy in suites:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        command = [sys.executable, root/'validation'/script, '--executable', result['binaries'][driver]['path'], '--report', report]
        if legacy: command += ['--profile', 'checked' if a.profile == 'checked' else 'release']
        p = run(command); assert p.returncode == 0, key
        result['audits'][key] = dict(path=str(report.resolve()), sha256=sha(report), returncode=p.returncode); save()
        # Compression changes allocated disk space only; preserve every logical byte.
        for artifact in report.parent.glob(report.stem+'*.json'):
            before = sha(artifact)
            run(['compact.exe', '/C', '/I', '/Q', artifact], capture_output=True, check=True)
            assert sha(artifact) == before
    for key, script in [('columns', 'compare_column_transformer.py'), ('union', 'compare_feature_union.py')]:
        profile = 'checked' if a.profile == 'checked' else 'release'
        p = run([sys.executable, root/'validation'/script, '--executable', result['binaries'][drivers[4]]['path'], '--profile', profile])
        assert p.returncode == 0, key
        original = root/'validation/results'/({'columns': 'column_transformer', 'union': 'feature_union'}[key]+'_'+profile+'.json')
        report = a.report.with_name(a.report.stem+'_'+key+'.json'); report.write_bytes(original.read_bytes())
        result['audits'][key] = dict(path=str(report.resolve()), sha256=sha(report), returncode=p.returncode); save()
    assert frozen == {p: sha(p) for p in frozen}, 'Validation inputs changed'
    result['status'] = 'complete'; save()


if __name__ == '__main__': main()
