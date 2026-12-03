"""Freeze dependencies and audit stored-entry CSR kernels in checked and scoped O3 builds."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
TESTS=['test_dense_kernel_rounding','test_kernel_mixed_products','test_kernel_csr_products','test_kernel_dispatch','test_kernel_sparse','test_kernel_randomized',
       'test_kernel_approximation','test_kernel_centering','test_kernel_ridge_extended','test_kernel_preimage',
       'test_kernel_svm_sparse','test_gp_kernel_models','test_gp_kernels','test_spectral_sparse',
       'test_sparse_label_diffusion','test_sparse_affinity','test_sparse_optics','test_optics_core_chunks']
DRIVERS=['reference_kernel_csr_product_driver','reference_kernel_dispatch_driver','reference_kernel_sparse_driver','reference_kernel_mixed_product_driver']
MODULES=['sklearn_kernel_dispatch']
SHIM=None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    work=args.report.resolve().parent/args.report.stem;work.mkdir(parents=True,exist_ok=True)
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=Path(SHIM).resolve() if SHIM is not None else Path(os.environ['TEMP'])/'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    files=[*ROOT.glob('src/*.f90'),*[ROOT/'test'/(n+'.f90') for n in TESTS],
           *[ROOT/'app'/(n+'.f90') for n in DRIVERS],*ROOT.glob('validation/*kernel*.py'),
           ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',compiler,shim,*args.deps.glob('*')]
    frozen={str(p):sha(p) for p in files};evidence={};outcomes=[]
    flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(args.deps.resolve())]
    scoped=['-O3','-funroll-loops'] if args.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    objects=[]
    for module in MODULES:
        obj=work/(module+'.o');objects.insert(0,obj)
        subprocess.run([str(compiler),*flags,*scoped,'-c',str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True)
    for folder,names in [('test',TESTS),('app',DRIVERS)]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(compiler),*flags,'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',
                            str(ROOT/folder/(name+'.f90')),*[str(p) for p in objects],str(args.deps.resolve()/'dependency.a'),
                            '-static-libgfortran',str(shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
            if folder=='test':
                p=subprocess.run([str(binary)],capture_output=True,text=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                outcomes.append(dict(program=name,binary_sha256=sha(binary),passed=True))
                print(args.profile,name,'PASS',flush=True)
    for key,script,driver in [('products','compare_kernel_csr_products.py',DRIVERS[0]),
                              ('mixed','compare_kernel_mixed_products.py',DRIVERS[3]),
                              ('dense_rounding','compare_dense_kernel_rounding.py',DRIVERS[1]),
                              ('dispatch','compare_kernel_dispatch.py',DRIVERS[1]),
                              ('dispatch_guards','check_kernel_dispatch_invalid_inputs.py',DRIVERS[1]),
                              ('kernel_pca','compare_kernel_sparse.py',DRIVERS[2])]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text());assert not result.get('failures',[])
        assert result.get('verification_complete',result.get('passed',True))
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files},'inputs changed during audit'
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,
        native=outcomes,evidence=evidence,inputs_sha256=frozen,object_sha256=sha(objects[-1]),
        objects_sha256={str(p):sha(p) for p in objects}),indent=2)+'\n')
    print(args.profile,'CSR product profile COMPLETE',flush=True)

if __name__=='__main__':main()
