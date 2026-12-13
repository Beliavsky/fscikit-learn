"""Reproduce the previous IPCA implementation's strict Source boundary record."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile
from build_incremental_csc import ROOT,OUT,FC
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-incremental-csc-')
    folder=work/'baseline';folder.mkdir(exist_ok=True)
    source=folder/'sklearn_incremental_pca.f90'
    source.write_bytes(subprocess.check_output(['git','show','f41b6ec4:src/sklearn_incremental_pca.f90'],cwd=ROOT))
    (OUT/'sklearn_incremental_pca_before.f90').write_bytes(source.read_bytes())
    archive,=list((work/'consumer/build').rglob('libincremental-csc-consumer.a'))
    includes=sorted({p.parent for p in (work/'consumer/build').rglob('*.mod')});shim=work/'windows_locale_copy.o'
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace',
        '-ffpe-trap=invalid,zero,overflow','-I'+str(folder),'-J'+str(folder),*['-I'+str(p) for p in includes]]
    obj=folder/'previous.o';exe=folder/'previous_boundary.exe'
    with (OUT/'baseline_build.log').open('w') as log:
        subprocess.run([str(FC),*flags,'-c',str(source),'-o',str(obj)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(FC),*flags,str(ROOT/'app/reference_incremental_boundary_driver.f90'),str(obj),str(archive),str(shim),
            '-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',str(exe)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with (OUT/'baseline_boundary.log').open('w') as log:
        result=subprocess.run([sys.executable,str(ROOT/'validation/compare_incremental_boundary.py'),'--executable',str(exe),
            '--report',str(OUT/'baseline_boundary.json')],env=env,stdout=log,stderr=subprocess.STDOUT)
    report=json.loads((OUT/'baseline_boundary.json').read_text())
    assert report['configurations']==192 and result.returncode==(1 if report['failures'] else 0)
    for index in report['failures']:
        row=report['records'][index]
        assert row['config']['dataset']=='offset' and row['config']['w']==1
        assert set(row['differences'])<={'train','query'} and row['returncode']==0 and row['source_error'] is None
    records={}
    for name in ['baseline','lapack_candidate']:
        directory=work/name
        if directory.exists():records[name]={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in directory.rglob('*') if p.is_file()}
    (OUT/'experiments.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Previous implementation:',len(report['failures']),'strict Source boundary differences recorded',flush=True)

if __name__=='__main__':main()
