"""Audit KernelPCA real degree in checked and scoped optimized builds.

Use a frozen, consistent dependency archive and its modules. Only KernelPCA is
overridden here; a separate fpm rebuild verifies all derived-type consumers.
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    work=args.report.resolve().parent/args.report.stem
    work.mkdir(parents=True,exist_ok=True)
    deps=args.deps.resolve()
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    shim=deps/'windows_locale_copy.o'
    tests=['test_kernel_real_degree','test_kernel_sparse','test_kernel_randomized','test_kernel_preimage','test_graph_learning']
    driver='reference_kernel_sparse_driver'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_kernel_pca','sklearn_manifold']
    files=[*[root/'src'/(n+'.f90') for n in modules],*[root/'test'/(n+'.f90') for n in tests],
           root/'app'/(driver+'.f90'),Path(__file__).resolve(),root/'validation/compare_kernel_real_degree.py',
           root/'validation/compare_kernel_sparse.py',compiler,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(deps)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if args.profile=='optimized' else checked
    objects=[]
    for module in modules:
        obj=work/(module+'.o')
        subprocess.run([str(compiler),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],check=True)
        objects.insert(0,obj)
    results=[];evidence={}
    for folder,names in [('test',tests),('app',[driver])]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(compiler),*flags,*checked,str(root/folder/(name+'.f90')),*map(str,objects),
                            str(deps/'dependency.a'),'-static-libgfortran',str(shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
            if folder=='test':
                proc=subprocess.run([str(binary)],capture_output=True,text=True)
                assert proc.returncode==0,(name,proc.stdout,proc.stderr)
                results.append(dict(program=name,binary_sha256=sha(binary),stdout=proc.stdout,passed=True))
                print(args.profile,name,'PASS',flush=True)
    for key,script in [('real_degree','compare_kernel_real_degree.py'),('retained','compare_kernel_sparse.py')]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        assert not json.loads(report.read_text())['failures']
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files},'audit inputs changed'
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,native=results,
                                         evidence=evidence,inputs_sha256=frozen,
                                         objects_sha256={str(p):sha(p) for p in objects}),indent=2)+'\n')
    print(args.profile,'KernelPCA real degree COMPLETE',flush=True)


if __name__=='__main__':
    main()
