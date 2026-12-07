"""Build an external fpm consumer against the real package, avoiding all-app relinks."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,tempfile


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fpm',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--work-dir',type=Path)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    work=a.work_dir.resolve() if a.work_dir else Path(tempfile.mkdtemp(prefix='fsklearn-joint-coordinate-composition-consumer-'))
    if a.work_dir:
        assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.name.startswith('fsklearn-joint-coordinate-composition-consumer-')
        assert (work/'fpm.toml').is_file()
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    shim=root/'validation/results/logistic_newton_cholesky/deps_fresh/windows_locale_copy.o'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    example=root/'example/joint_coordinate_composition.f90'
    inputs=[*root.glob('src/*.f90'),*root.glob('src/*.c'),root/'fpm.toml',example,
            root/'THIRD_PARTY_NOTICES.md',root/'LICENSE',Path(__file__),root/'validation/check_joint_coordinate_composition_snapshot.py',a.fpm,compiler,shim]
    vendor=subprocess.run(['git','ls-files','vendor'],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout.splitlines()
    inputs.extend(root/p for p in vendor)
    frozen={str(p):sha(p) for p in inputs}
    (work/'app').mkdir(exist_ok=True);shutil.copy2(example,work/'app/main.f90')
    (work/'fpm.toml').write_text('name="joint-coordinate-composition-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+root.as_posix()+'"}\n')
    command=[str(a.fpm.resolve()),'run','--compiler','gfortran.exe','--c-compiler','gcc.exe',
        '--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow',
        '--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
    a.report.parent.mkdir(parents=True,exist_ok=True)
    log=a.report.with_suffix('.log')
    with log.open('w') as output:
        p=subprocess.run(command,cwd=work,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
    assert frozen=={str(p):sha(p) for p in inputs}
    content=log.read_text(errors='replace')
    passed=p.returncode==0 and 'Joint coordinate predictions:' in content
    binaries={str(p):sha(p) for p in (work/'build').rglob('*.exe')}
    result=dict(passed=passed,returncode=p.returncode,workspace=str(work),command=command,
                scope='checked fpm external consumer of actual package and all three vendor dependencies; optional incremental rebuild after an initial fresh build; facade example',
                inputs_sha256=frozen,manifest_sha256=sha(work/'fpm.toml'),example_copy_sha256=sha(work/'app/main.f90'),
                log_sha256=sha(log),binaries_sha256=binaries)
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    if passed:
        from check_joint_coordinate_composition_snapshot import capture
        capture(root,a.report.parent,work)
    print('External fpm consumer:',passed,'workspace:',work,flush=True)
    raise SystemExit(not passed)

if __name__=='__main__':run()
