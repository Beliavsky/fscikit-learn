"""Fresh FastMCD selection, moments, LU criteria and retained covariance integration."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys

TESTS=['test_mcd_selection','test_robust_quantiles','test_robust_postprocess','test_robust_covariance','test_covariance','test_covariance_functions',
       'test_covariance_precision','test_graphical_lasso','test_graphical_function','test_graphical_lasso_cv',
       'test_pipeline','test_frozen','test_neighbors_outlier']
DRIVERS=['reference_robust_postprocess_driver','reference_robust_covariance_driver','reference_robust_quantile_driver','reference_fast_mcd_selection_driver']


def retained(root):
    import re
    def previous(name):
        return subprocess.run(['git','show','5249346:src/'+name],stdin=subprocess.DEVNULL,
                              capture_output=True,text=True,check=True).stdout
    old=previous('sklearn_robust_covariance.f90');new=(root/'src/sklearn_robust_covariance.f90').read_text()
    header=old[:old.index('\ncontains\n')].replace('only:numpy_argpartition','only:numpy_argsort,numpy_argpartition')
    header=header.replace('  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum',
                          '  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum\n  use sklearn_determinant,only:fast_logdet')
    assert header==new[:new.index('\ncontains\n')],'fitted types or interfaces changed'
    start='  subroutine robust_fit'
    assert old[old.index(start):]==new[new.index(start):],'public fit/postprocessing/scoring method bodies changed'
    def body(text,name):
        match=re.search(r'(?m)^  (?:real\(dp\) )?(?:subroutine|function) '+name+r'\b',text)
        end=re.search(r'(?m)^  end (?:function|subroutine)\b',text[match.end():])
        return text[match.start():match.end()+end.end()]
    for name in ['distances','permutation']:assert body(old,name)==body(new,name),name
    expected=body(old,'inverse_covariance').replace('    call symmetric_eigen',
                                                  '    call check_x(covariance)\n    call symmetric_eigen')
    assert expected==body(new,'inverse_covariance'),'precision math changed beyond Source finite check'
    names=['sklearn_robust_quantiles.f90','sklearn_robust_math.c','sklearn_covariance_functions.f90',
           'sklearn_covariance.f90','sklearn_kernel_dispatch.f90','sklearn_numpy_ordering.f90',
           'sklearn_determinant.f90','sklearn_logdet_core.f90','sklearn_legacy_rng.f90','sklearn.f90']
    for name in names:assert previous(name)==(root/'src'/name).read_text(),name
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--work-dir',type=Path,help='Optional executable workspace outside report/cleanup directories.')
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.work_dir.resolve() if a.work_dir else a.report.resolve().with_suffix('')
    work.mkdir(parents=True,exist_ok=True);os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    scripts=['compare_robust_postprocess.py','compare_robust_covariance.py','check_robust_quantiles.py',
             'check_robust_postprocess_guards.py','check_robust_postprocess_memory.py',
             'compare_fast_mcd_selection.py','check_fast_mcd_selection_memory.py']
    files=[*[root/'src'/n for n in ['sklearn_robust_covariance.f90','sklearn_robust_quantiles.f90','sklearn_robust_math.c','sklearn_numpy_ordering.f90','sklearn_determinant.f90','sklearn_logdet_core.f90']],
           *[root/'test'/(n+'.f90') for n in TESTS],*[root/'app'/(n+'.f90') for n in DRIVERS],
           *[root/'validation'/n for n in scripts],Path(__file__).resolve(),fc,fc.with_name('gcc.exe'),
           root/'validation/robust_math_state_probe.c',root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',root/'LICENSES/Boost-1.0',
           root/'LICENSES/scipy-cephes-igam-BSD',root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',
           root/'LICENSES/x86-simd-sort-BSD',root/'LICENSES/OpenBLAS-LICENSE',root/'LICENSES/OpenBLAS-level3-BSD',*deps.glob('*')]
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in files};preserved=retained(root)
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    cobj=work/'sklearn_robust_math.o'
    subprocess.run([str(fc.with_name('gcc.exe')),'-std=c99','-Wall','-Wextra','-Werror',*(['-O3'] if a.profile=='optimized' else []),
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
    probe=work/'robust_math_state_probe.exe'
    subprocess.run([str(fc.with_name('gcc.exe')),'-std=c99','-Wall','-Wextra','-Werror','-O3',
                    str(root/'validation/robust_math_state_probe.c'),str(cobj),'-o',str(probe)],stdin=subprocess.DEVNULL,check=True)
    result=subprocess.run([str(probe)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)
    binaries['robust_math_state_probe']=dict(path=str(probe),sha256=sha(probe))
    control_state=dict(passed=True,stdout=result.stdout,stderr=result.stderr)
    evidence={}
    for key,script,driver in [('source',scripts[0],DRIVERS[0]),('legacy',scripts[1],DRIVERS[1]),
                             ('quantiles',scripts[2],DRIVERS[2]),('guards',scripts[3],'test_robust_postprocess'),
                             ('memory',scripts[4],'test_robust_postprocess'),('selection',scripts[5],DRIVERS[3]),
                             ('selection_memory',scripts[6],DRIVERS[3])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],
                        '--report',str(report),*(['--workers','4'] if key in ['source','selection'] else []),
                        *(['--allow-singular-certificates'] if key=='selection' else [])],stdin=subprocess.DEVNULL,check=True)
        result=json.loads(report.read_text());assert result.get('passed',True) and not result.get('failures',[])
        if key=='selection':
            assert result['configurations']==473 and result['univariate_bitwise_cases']>=400
            assert set(result['source_failures'])<={397,400}
        if key=='legacy':assert all(c['kind']=='sklearn' for c in result['checks'])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in [*objects,facade]},
        retained_sources_verified=preserved,math_control_state=control_state),indent=2)+'\n')
    print(a.profile,'FastMCD selection profile COMPLETE',flush=True)


if __name__=='__main__':main()
