"""Frozen checked/scoped-O3 validation of independent and chained regression bases."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]
    deps = root/'validation/results/multioutput_bases/deps_fresh'; work = a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-multioutput-bases-')
    work.mkdir(exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = ['sklearn_multioutput','sklearn']
    tests = ['test_multioutput_bases','test_multioutput','test_regressor_chain','test_classifier_chain','test_sparse_multioutput','test_sparse_chains','test_incremental_multioutput','test_matrix_validation']
    helpers = []
    drivers = ['reference_multioutput_bases_driver','reference_multioutput_driver','reference_sparse_multioutput_driver','reference_chain_driver','reference_sparse_chain_driver']
    examples = ['multioutput_bases']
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
    expected='multioutput regressor base has no native partial_fit'
    p=run([result['binaries']['test_multioutput_bases']['path'],'partial'],capture_output=True,text=True)
    result['guards'].append(dict(mode='partial',expected=expected,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
    report = a.report.with_name(a.report.stem+'_memory.json')
    p = run([sys.executable, root/'validation/check_multioutput_bases_memory.py', '--executable', result['binaries']['test_multioutput_bases']['path'], '--report', report])
    assert p.returncode == 0; result['memory'] = dict(path=str(report.resolve()), sha256=sha(report)); save()
    report=a.report.with_name(a.report.stem+'_bases.json')
    p=run([sys.executable,root/'validation/compare_multioutput_bases.py','--executable',result['binaries'][drivers[0]]['path'],'--report',report]);assert p.returncode==0
    result['audits']['bases']=dict(path=str(report.resolve()),sha256=sha(report));save()
    for artifact in report.parent.glob(report.stem+'*.json'):compact(artifact)
    for key,script,driver in [('multioutput','compare_multioutput.py',drivers[1]),('sparse_multioutput','compare_sparse_multioutput.py',drivers[2]),('chains','compare_chains.py',drivers[3]),('sparse_chains','compare_sparse_chains.py',drivers[4])]:
        folder=work/key;folder.mkdir(exist_ok=True)
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--results-dir',folder,'--seed','0','--seed','17']);assert p.returncode==0,key
        original=folder/(('multioutput' if key=='sparse_multioutput' else key)+'.json');report=a.report.with_name(a.report.stem+'_'+key+'.json');shutil.copy2(original,report)
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report));save();compact(report)
    assert frozen == {p: sha(p) for p in frozen}, 'Validation inputs changed'
    result['status'] = 'complete'; save()


if __name__ == '__main__': main()
