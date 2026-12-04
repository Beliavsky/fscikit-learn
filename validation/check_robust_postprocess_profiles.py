"""Fresh checked and scoped optimized robust postprocessing integration."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys

TESTS=['test_robust_postprocess','test_robust_covariance','test_covariance','test_covariance_functions',
       'test_covariance_precision','test_graphical_lasso','test_graphical_function','test_graphical_lasso_cv',
       'test_pipeline','test_frozen','test_neighbors_outlier']
DRIVERS=['reference_robust_postprocess_driver','reference_robust_covariance_driver','reference_robust_quantile_driver']


def retained(root):
    old=subprocess.run(['git','show','22eaeed:src/sklearn_robust_covariance.f90'],stdin=subprocess.DEVNULL,
                       capture_output=True,text=True,check=True).stdout
    new=(root/'src/sklearn_robust_covariance.f90').read_text()
    # Every previous procedure, including the complete fit/search path, is retained.
    first='  function covariance_of';last='  function pack_rows'
    prefix=new[new.index(first):new.index('  real(dp) function postprocess_median')]
    assert prefix==old[old.index(first):old.index(last)]
    assert new[new.index(last):]==old[old.index(last):]
    for name in ['sklearn_covariance_functions','sklearn_covariance','sklearn_pipeline','sklearn']:
        before=subprocess.run(['git','show','22eaeed:src/'+name+'.f90'],stdin=subprocess.DEVNULL,
                              capture_output=True,text=True,check=True).stdout
        assert before==(root/'src'/(name+'.f90')).read_text(),name
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve();work=a.report.resolve().with_suffix('')
    work.mkdir(parents=True,exist_ok=True);os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    scripts=['compare_robust_postprocess.py','compare_robust_covariance.py','check_robust_quantiles.py',
             'check_robust_postprocess_guards.py','check_robust_postprocess_memory.py']
    files=[*[root/'src'/n for n in ['sklearn_robust_covariance.f90','sklearn_robust_quantiles.f90','sklearn_robust_math.c']],
           *[root/'test'/(n+'.f90') for n in TESTS],*[root/'app'/(n+'.f90') for n in DRIVERS],
           *[root/'validation'/n for n in scripts],Path(__file__).resolve(),fc,fc.with_name('gcc.exe'),
           root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',root/'LICENSES/Boost-1.0',
           root/'LICENSES/scipy-cephes-igam-BSD',root/'LICENSES/scikit-learn-COPYING',*deps.glob('*')]
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in files};preserved=retained(root)
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    cobj=work/'sklearn_robust_math.o'
    subprocess.run([str(fc.with_name('gcc.exe')),'-std=c99','-Wall','-Wextra','-Werror',
                    '-c',str(root/'src/sklearn_robust_math.c'),'-o',str(cobj)],stdin=subprocess.DEVNULL,check=True)
    objects=[cobj]
    for module in ['sklearn_robust_quantiles','sklearn_robust_covariance']:
        obj=work/(module+'.o');subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),
                    '-o',str(obj)],stdin=subprocess.DEVNULL,check=True);objects.insert(0,obj)
    facade=work/'sklearn.o'
    subprocess.run([str(fc),*flags,*checked,'-c',str(root/'src/sklearn.f90'),'-o',str(facade)],stdin=subprocess.DEVNULL,check=True)
    binaries={};native=[]
    for folder,names in [('test',TESTS),('app',DRIVERS)]:
        for name in names:
            exe=work/(name+'.exe');subprocess.run([str(fc),*flags,*checked,str(root/folder/(name+'.f90')),
                *map(str,objects),str(deps/'dependency.a'),'-static-libgfortran',str(deps/'windows_locale_copy.o'),
                '-Wl,--wrap=setlocale','-o',str(exe)],stdin=subprocess.DEVNULL,check=True)
            binaries[name]=dict(path=str(exe),sha256=sha(exe))
            if folder=='test':
                p=subprocess.run([str(exe)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(dict(program=name,passed=True,stdout=p.stdout,stderr=p.stderr))
                print(a.profile,name,'PASS',flush=True)
    evidence={}
    for key,script,driver in [('source',scripts[0],DRIVERS[0]),('legacy',scripts[1],DRIVERS[1]),
                             ('quantiles',scripts[2],DRIVERS[2]),('guards',scripts[3],TESTS[0]),('memory',scripts[4],TESTS[0])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],
                        '--report',str(report),*(['--workers','4'] if key=='source' else [])],stdin=subprocess.DEVNULL,check=True)
        result=json.loads(report.read_text());assert result.get('passed',True) and not result.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in [*objects,facade]},
        retained_sources_verified=preserved),indent=2)+'\n')
    print(a.profile,'robust postprocess profile COMPLETE',flush=True)


if __name__=='__main__':main()
