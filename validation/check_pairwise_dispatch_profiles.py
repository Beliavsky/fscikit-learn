"""Freeze dependencies and audit public distance dispatch in checked/scoped O3 builds."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def function_body(text):
    a=text.index('  function pairwise_distances(')
    return text[a:text.index('  end function',a)+len('  end function\n')]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.report.resolve().parent/a.report.stem;work.mkdir(parents=True,exist_ok=True)
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    old=subprocess.run(['git','show','208de24:src/sklearn_metrics.f90'],capture_output=True,text=True,check=True).stdout
    legacy=function_body((root/'src/sklearn_model_distances.f90').read_text())
    assert legacy==function_body(old),'retained estimator arithmetic changed'
    modules=['sklearn_pairwise_reductions','sklearn_pairwise_distances']
    files=[*[root/'src'/(n+'.f90') for n in modules],*root.glob('src/sklearn_model_distances.f90'),
           *[root/'validation'/n for n in ['compare_pairwise_dispatch.py','check_pairwise_dispatch_guards.py',
                                          'check_pairwise_dispatch_memory.py','compare_kernel_sparse.py']],
           Path(__file__).resolve(),root/'test/test_pairwise_dispatch.f90',root/'app/reference_pairwise_dispatch_driver.f90',
           root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',compiler,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    objects=[]
    for module in modules:
        obj=work/(module+'.o')
        subprocess.run([str(compiler),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],check=True)
        objects.insert(0,obj)
    binaries={}
    for folder,name in [('test','test_pairwise_dispatch'),('app','reference_pairwise_dispatch_driver')]:
        binary=work/(name+'.exe')
        subprocess.run([str(compiler),*flags,*checked,str(root/folder/(name+'.f90')),*map(str,objects),
                        str(deps/'dependency.a'),'-static-libgfortran',str(deps/'windows_locale_copy.o'),
                        '-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        binaries[name]=dict(path=str(binary),sha256=sha(binary))
        if folder=='test':subprocess.run([str(binary)],check=True)
    evidence={}
    for key,script,binary in [('source','compare_pairwise_dispatch.py','reference_pairwise_dispatch_driver'),
                              ('guards','check_pairwise_dispatch_guards.py','test_pairwise_dispatch'),
                              ('memory','check_pairwise_dispatch_memory.py','test_pairwise_dispatch')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[binary]['path'],
                        '--report',str(report),*(['--workers','4'] if key=='source' else [])],check=True)
        r=json.loads(report.read_text());assert r.get('passed',True) and not r.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files},'audit inputs changed'
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},
        retained_model_body_sha256=hashlib.sha256(legacy.encode()).hexdigest()),indent=2)+'\n')
    print(a.profile,'public distance dispatch COMPLETE',flush=True)


if __name__=='__main__':main()
