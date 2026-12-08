"""Frozen checked/scoped-O3 validation of joint coordinate composition and model selection."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    deps = root/'validation/results/joint_coordinate_composition/deps_fresh'; work = a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-joint-coordinate-composition-')
    work.mkdir(exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = ['sklearn_matrix_regression', 'sklearn_compose', 'sklearn_pipeline', 'sklearn_matrix_models', 'sklearn']
    tests = ['test_joint_coordinate_composition', 'test_matrix_validation', 'test_matrix_search', 'test_pipeline_matrix', 'test_target_csr', 'test_composition_linear_controls']
    helpers = []
    drivers = ['reference_joint_coordinate_composition_driver', 'reference_joint_coordinate_selection_driver', 'reference_composition_linear_controls_driver', 'reference_target_csr_driver', 'reference_pipeline_mixed_driver']
    examples = ['joint_coordinate_composition']
    files = [*root.glob('src/*.f90'), *root.glob('validation/*.py'), *deps.iterdir(),
             *[root/'app'/(n+'.f90') for n in helpers+drivers],
             *[root/'test'/(n+'.f90') for n in tests], *[root/'example'/(n+'.f90') for n in examples],
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', fc, Path(sys.executable)]
    frozen = {str(p.resolve()): sha(p) for p in files if p.is_file()}
    result = dict(profile=a.profile, status='running', inputs_sha256=frozen, objects_sha256={}, binaries={}, native=[], guards=[], audits={})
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
    messages = {'unfitted': 'TransformedTargetRegressor is not fitted', 'invalid_csr': 'CSR column index is out of bounds',
                'empty': 'TransformedTargetRegressor CSR X must be nonempty', 'samples': 'X and y sample counts differ',
                'weights': 'TransformedTargetRegressor weight length mismatch',
                'negative_weights': 'TransformedTargetRegressor score predictions must be finite',
                'transform_samples': 'TransformedTargetRegressor transformed sample count mismatch',
                'width': 'TransformedTargetRegressor query feature width mismatch',
                'vector': 'TransformedTargetRegressor vector prediction requires one output'}
    for mode, expected in messages.items():
        p = run([result['binaries']['test_target_csr']['path'], mode], capture_output=True, text=True)
        record = dict(mode=mode, expected=expected, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
        result['guards'].append(record); save()
        assert p.returncode and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error']), record
    for mode, expected in {'invalid_solver': 'positive Ridge requires auto or lbfgs',
                           'invalid_lbfgs': 'Ridge lbfgs requires positive coefficients'}.items():
        p = run([result['binaries']['test_composition_linear_controls']['path'], mode], capture_output=True, text=True)
        record = dict(mode=mode, expected=expected, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
        result['guards'].append(record); save()
        assert p.returncode and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error']), record
    report = a.report.with_name(a.report.stem+'_memory.json')
    p = run([sys.executable, root/'validation/check_joint_coordinate_composition_memory.py', '--executable', result['binaries']['test_joint_coordinate_composition']['path'], '--report', report])
    assert p.returncode == 0; result['memory'] = dict(path=str(report.resolve()), sha256=sha(report)); save()
    for key, script, driver, legacy in [('joint', 'compare_joint_coordinate_composition.py', drivers[0], False),
            ('selection', 'compare_joint_coordinate_selection.py', drivers[1], False),
            ('linear_controls', 'compare_composition_linear_controls.py', drivers[2], False),
            ('target_csr', 'compare_target_csr.py', drivers[3], False),
            ('pipeline_mixed', 'compare_pipeline_mixed.py', drivers[4], False)]:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        command = [sys.executable, root/'validation'/script, '--executable', result['binaries'][driver]['path'], '--report', report]
        if key == 'target_csr':
            command += ['--oracles', root/'validation/results/target_csr/preliminary_oracles.json',
                        '--oracle-source', root/'validation/results/target_csr/attempt2/compare_target_csr.py']
        if legacy: command += ['--profile', 'checked' if a.profile == 'checked' else 'release']
        p = run(command); assert p.returncode == 0, key
        result['audits'][key] = dict(path=str(report.resolve()), sha256=sha(report), returncode=p.returncode); save()
        for artifact in report.parent.glob(report.stem+'*.json'):
            digest = sha(artifact); run(['compact.exe', '/C', '/I', '/Q', artifact], capture_output=True, check=True)
            assert sha(artifact) == digest
    assert frozen == {p: sha(p) for p in frozen}, 'Validation inputs changed'
    result['status'] = 'complete'; save()


if __name__ == '__main__': main()
