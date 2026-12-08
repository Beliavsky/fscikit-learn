"""Frozen target-transformer parameter profiles and a fresh actual-fpm consumer."""
from pathlib import Path
import concurrent.futures, hashlib, json, os, shutil, subprocess, sys, tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'validation/results/coordinate_cv_parameters'; out.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='fsklearn-coordinate-cv-parameters-final-'))
    (out/'final_workspace.txt').write_text(str(work)+'\n')
    deps = root/'validation/results/range_parameters/deps_fresh'
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env = dict(os.environ, PATH=str(fc.parent)+os.pathsep+os.environ['PATH'], OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests = ['test_coordinate_cv_parameters','test_coordinate_cv','test_coordinate_cv_paths','test_coordinate_cv_splits','test_coordinate_cv_composition','test_multitask_cv','test_multitask_cv_splits','test_parameter_space','test_range_parameters','test_matrix_search']
    inputs = [*root.glob('src/*.f90'), *root.glob('src/*.c'), *root.glob('validation/*.py'), *deps.iterdir(),
              *[root/'test'/(n+'.f90') for n in tests], root/'app/reference_coordinate_cv_parameter_driver.f90',
              out/'reference_oracles.json', root/'fpm.toml', root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', fc, Path(sys.executable), root/'validation/tools/fpm-0.14.0.exe']
    inputs += [root/p for p in subprocess.run(['git','ls-files','vendor'], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()]
    frozen = {str(p.resolve()): sha(p) for p in inputs if p.is_file()}
    def compact(path):
        before = sha(path)
        subprocess.run(['compact.exe','/C','/I','/Q',str(path)], capture_output=True, check=True)
        assert sha(path) == before
    def profile(name):
        folder = work/name; folder.mkdir()
        result = dict(profile=name, status='running', inputs_sha256=frozen, commands=[], binaries={}, native=[])
        report = out/(name+'.json')
        def save(): report.write_text(json.dumps(result, indent=2)+'\n')
        def run(cmd, **kw):
            result['commands'].append(list(map(str, cmd))); save()
            return subprocess.run(list(map(str, cmd)), env=env, stdin=subprocess.DEVNULL, **kw)
        save()
        with (out/(name+'.log')).open('w') as log:
            flags = ['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form',
                     '-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
            checked = ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
            objects=[];result['objects']={}
            for module in ['sklearn_search_adapters','sklearn_matrix_models']:
                obj=folder/(module+'.o')
                run([fc,*flags,*(['-O3'] if name == 'optimized' else checked),'-c',root/'src'/(module+'.f90'),'-o',obj], stdout=log, stderr=subprocess.STDOUT, check=True)
                objects.append(obj);result['objects'][str(obj)]=sha(obj)
            for test in tests+['reference_coordinate_cv_parameter_driver']:
                exe = folder/(test+'.exe'); source = root/('app' if test.startswith('reference_') else 'test')/(test+'.f90')
                run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o',
                     '-static-libgfortran','-Wl,--wrap=setlocale','-o',exe], stdout=log, stderr=subprocess.STDOUT, check=True)
                compact(exe); result['binaries'][test] = dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size); save()
                if not test.startswith('reference_'):
                    p = run([exe], capture_output=True, text=True)
                    result['native'].append(dict(program=test,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)); save()
                    assert p.returncode == 0, result['native'][-1]
            result['guards']=[]
            for mode,expected in [('lasso_ratio','LassoCV does not expose l1_ratio'),('joint_lasso_ratio','MultiTaskLassoCV does not expose l1_ratio'),
                                  ('alpha','unsupported native search parameter: alpha'),('warm_start','unsupported native search parameter: warm_start'),
                                  ('precompute','search coordinate CV precompute requires bool or auto')]:
                p=run([result['binaries']['test_coordinate_cv_parameters']['path'],mode],capture_output=True,text=True)
                result['guards'].append(dict(mode=mode,expected=expected,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                assert p.returncode and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
            comparison = out/(name+'_source.json')
            run([sys.executable,root/'validation/compare_coordinate_cv_parameters.py','--executable',exe,'--report',comparison,'--oracles',out/'reference_oracles.json'], stdout=log, stderr=subprocess.STDOUT, check=True)
            result['comparison'] = dict(path=str(comparison),sha256=sha(comparison))
        assert frozen == {p:sha(p) for p in frozen}, 'Frozen inputs changed'
        result['status']='complete'; save(); print(name,'PASS',flush=True)
        return dict(profile=name,returncode=0)
    def package():
        folder = work/'consumer'; (folder/'app').mkdir(parents=True)
        shutil.copy2(root/'test/test_coordinate_cv_parameters.f90',folder/'app/main.f90')
        (folder/'fpm.toml').write_text('name="coordinate-cv-parameters-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+root.as_posix()+'"}\n')
        command = [root/'validation/tools/fpm-0.14.0.exe','run','--compiler','gfortran.exe','--c-compiler','gcc.exe',
                   '--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow',
                   '--link-flag','-static-libgfortran '+(deps/'windows_locale_copy.o').as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
        with (out/'package.log').open('w') as log:
            p = subprocess.run(list(map(str,command)),cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        artifacts = {str(p):sha(p) for p in (folder/'build').rglob('*') if p.is_file() and p.suffix in ['.a','.mod','.exe']}
        assert frozen == {p:sha(p) for p in frozen}, 'Frozen inputs changed'
        result = dict(passed=p.returncode==0,returncode=p.returncode,workspace=str(folder),command=list(map(str,command)),inputs_sha256=frozen,
                      artifacts_sha256=artifacts,log_sha256=sha(out/'package.log'))
        (out/'package.json').write_text(json.dumps(result,indent=2)+'\n')
        assert result['passed'], 'See package.log'
        assert 'coordinate CV parameter tests passed' in (out/'package.log').read_text()
        for path in artifacts: compact(Path(path))
        print('fresh fpm consumer PASS',flush=True)
        return dict(profile='package',returncode=0)
    terminal=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(profile,n):n for n in ['checked','optimized']};tasks[pool.submit(package)]='package'
        for future in concurrent.futures.as_completed(tasks):
            try:terminal.append(future.result())
            except Exception as error:
                terminal.append(dict(profile=tasks[future],returncode=1,error=repr(error)));print(tasks[future],repr(error),flush=True)
    (out/'terminal.json').write_text(json.dumps(terminal,indent=2)+'\n')
    assert all(v['returncode']==0 for v in terminal),terminal


if __name__ == '__main__':main()
