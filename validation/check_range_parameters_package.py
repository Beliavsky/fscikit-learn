"""Fresh fpm rebuild and snapshot for the expanded parameter_value layout."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,tempfile


def main():
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/range_parameters';out.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='fsklearn-range-parameters-consumer-'))
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=root/'validation/tools/fpm-0.14.0.exe'
    shim=root/'validation/results/multioutput_bases/deps_fresh/windows_locale_copy.o'
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    sources=[*root.glob('src/*.f90'),*root.glob('src/*.c'),root/'fpm.toml',root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
             root/'test/test_range_parameters.f90',Path(__file__),fc,fpm,shim]
    sources += [root/p for p in subprocess.run(['git','ls-files','vendor'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines()]
    frozen={str(p.resolve()):sha(p) for p in sources}
    (work/'app').mkdir();shutil.copy2(root/'test/test_range_parameters.f90',work/'app/main.f90')
    (work/'fpm.toml').write_text('name="range-parameters-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+root.as_posix()+'"}\n')
    cmd=[str(fpm),'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror',
         '--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag',
         '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
    log=out/'package.log'
    with log.open('w') as stream:p=subprocess.run(cmd,cwd=work,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
    assert frozen=={p:sha(p) for p in frozen},'Package inputs changed'
    result=dict(passed=p.returncode==0,returncode=p.returncode,workspace=str(work),command=cmd,inputs_sha256=frozen,
                manifest_sha256=sha(work/'fpm.toml'),consumer_sha256=sha(work/'app/main.f90'),log_sha256=sha(log),artifacts={})
    report=out/'package.json'
    report.write_text(json.dumps(result,indent=2)+'\n')
    assert result['passed'],'See package.log'
    assert 'range parameter tests passed' in log.read_text()
    snapshot=out/'deps_fresh';snapshot.mkdir(exist_ok=True)
    archives=list((work/'build').rglob('librange-parameters-consumer.a'));assert len(archives)==1
    files=[(archives[0],'dependency.a'),*[(p,p.name) for p in (work/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]
    assert len(files)==293,len(files)
    for path,name in files:
        target=snapshot/name;shutil.copy2(path,target)
        result['artifacts'][str(path)]=dict(copy=str(target.resolve()),sha256=sha(path))
    result['binaries']={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in (work/'build').rglob('*.exe')}
    report.write_text(json.dumps(result,indent=2)+'\n')
    for p in [*[p for p,n in files],*snapshot.iterdir(),*[Path(p) for p in result['binaries']]]:
        before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
    print('Fresh range-parameter fpm consumer PASS;',len(files),'snapshot files;',work,flush=True)


if __name__=='__main__':main()
