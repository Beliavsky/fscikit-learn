"""Frozen checked/scoped-O3 validation of SVR composition and pairwise model selection."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    deps = root/'validation/results/svr_composition/deps_fresh'; work = a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-svr-composition-')
    work.mkdir(exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = ['sklearn_linear_svm', 'sklearn_svm', 'sklearn_svm_clone', 'sklearn_base_dispatch', 'sklearn_sparse_base_dispatch', 'sklearn_matrix_regression', 'sklearn_compose', 'sklearn_pipeline', 'sklearn_search_adapters', 'sklearn_matrix_models', 'sklearn_search', 'sklearn_validation', 'sklearn']
    tests = ['test_svr_composition', 'test_validation', 'test_search', 'test_learning_curves', 'test_matrix_validation', 'test_matrix_search', 'test_matrix_curves', 'test_matrix_permutation', 'test_linear_svm_sparse', 'test_linear_svr_dual']
    helpers = []
    drivers = ['reference_svr_composition_driver', 'reference_svr_selection_driver', 'reference_svr_ensemble_driver', 'reference_validation_driver', 'reference_search_driver']
    examples = ['svr_composition']
    files = [*root.glob('src/*.f90'), *root.glob('src/*.c'), *root.glob('validation/*.py'), *deps.iterdir(),
             *[root/'app'/(n+'.f90') for n in helpers+drivers],
             *[root/'test'/(n+'.f90') for n in tests], *[root/'example'/(n+'.f90') for n in examples],
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', fc, Path(sys.executable)]
    frozen = {str(p.resolve()): sha(p) for p in files if p.is_file()}
    result = dict(profile=a.profile, status='running', inputs_sha256=frozen, objects_sha256={}, binaries={}, native=[], guards=[], audits={})
    def save(): a.report.write_text(json.dumps(result, indent=2)+'\n')
    def run(cmd, **kw): return subprocess.run(list(map(str, cmd)), stdin=subprocess.DEVNULL, **kw)
    def compact(path):
        before=sha(path)
        run(['compact.exe','/C','/I','/Q',path],capture_output=True,text=True,check=True)
        assert sha(path)==before,path
    flags = ['-ffree-line-length-none' , '-fimplicit-none', '-Werror=implicit-interface', '-ffree-form',
             '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    objects = []; save()
    for folder, names in [('src', modules), ('app', helpers)]:
        for name in names:
            obj = work/(name+'.o')
            options = ['-O3', '-funroll-loops'] if folder == 'src' and a.profile == 'optimized' else checked
            run([fc, *flags, *options, '-c', root/folder/(name+'.f90'), '-o', obj], check=True)
            compact(obj);objects.append(obj); result['objects_sha256'][str(obj)] = sha(obj); save()
    for folder, names in [('test', tests), ('example', examples), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            run([fc, *flags, *checked, root/folder/(name+'.f90'), *objects, deps/'dependency.a',
                 deps/'windows_locale_copy.o', '-static-libgfortran', '-Wl,--wrap=setlocale', '-o', exe], check=True)
            compact(exe)
            result['binaries'][name] = dict(path=str(exe), sha256=sha(exe), bytes=exe.stat().st_size); save()
            if folder != 'app':
                p = run([exe], capture_output=True, text=True)
                result['native'].append(dict(program=name, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)); save()
                print(a.profile, name, p.returncode, flush=True); assert p.returncode == 0, result['native'][-1]
    messages = {'joint':'TransformedTargetRegressor base has no joint multi-target fit',
                'negative_iter':'LinearSVR max_iter must be nonnegative',
                'zero_tol':'linear SVM tolerance must be positive'}
    for mode,expected in messages.items():
        p=run([result['binaries']['test_svr_composition']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,expected=expected,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
        result['guards'].append(record);save()
        assert p.returncode and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    report = a.report.with_name(a.report.stem+'_memory.json')
    p = run([sys.executable, root/'validation/check_svr_composition_memory.py', '--executable', result['binaries']['test_svr_composition']['path'], '--report', report])
    assert p.returncode == 0; result['memory'] = dict(path=str(report.resolve()), sha256=sha(report)); save()
    for key,script,driver in [('composition','compare_svr_composition.py',drivers[0]),
                              ('selection','compare_svr_selection.py',drivers[1]),
                              ('ensembles','compare_svr_ensembles.py',drivers[2])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report])
        assert p.returncode==0,key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
        for artifact in report.parent.glob(report.stem+'*.json'):compact(artifact)
    legacy_profile='checked' if a.profile=='checked' else 'release'
    for key,script,driver in [('cross_validate','compare_cross_validate.py',drivers[3]),
                              ('cross_val_predict','compare_cross_val_predict.py',drivers[3]),
                              ('search','compare_search.py',drivers[4])]:
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--profile',legacy_profile])
        assert p.returncode==0,key
        original=root/'validation/results'/(key+'_'+legacy_profile+'.json')
        report=a.report.with_name(a.report.stem+'_'+key+'.json');shutil.copy2(original,report)
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save();compact(report)
    assert frozen == {p: sha(p) for p in frozen}, 'Validation inputs changed'
    result['status'] = 'complete'; save()


if __name__ == '__main__': main()
