"""Freeze and audit sparse DummyClassifier against sklearn in checked/scoped-O3 profiles."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    c=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(c.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    work=a.report.with_suffix('');work.mkdir(parents=True,exist_ok=True)
    tests=['test_dummy_sparse','test_discriminant_dummy_kernel']
    drivers=['reference_dummy_sparse_driver','reference_dummy_extended_driver','reference_dummy_extended_invalid_driver']
    scripts=['compare_dummy_sparse.py','compare_dummy_extended.py','check_dummy_extended_invalid_inputs.py',
             'check_dummy_sparse_memory.py']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[ROOT/'src/sklearn_dummy.f90',*[ROOT/'test'/(n+'.f90') for n in tests],
           *[ROOT/'app'/(n+'.f90') for n in drivers],*[ROOT/'validation'/n for n in scripts],Path(__file__),c,*a.deps.glob('*')]
    frozen={str(p):sha(p) for p in paths}
    base=['-ffree-line-length-none','-I'+str(work.resolve()),'-I'+str(a.deps.resolve()),'-J'+str(work.resolve())]
    check=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=check if a.profile=='checked' else ['-O3','-funroll-loops']
    obj=work/'sklearn_dummy.o'
    subprocess.run([str(c),*base,*scoped,'-c',str(ROOT/'src/sklearn_dummy.f90'),'-o',str(obj)],check=True)
    binaries={};native=[]
    for folder,names in [('test',tests),('app',drivers)]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(c),*base,*check,str(ROOT/folder/(name+'.f90')),str(obj),str(a.deps.resolve()/'dependency.a'),
                            '-static-libgfortran','-o',str(binary)],check=True)
            binaries[name]=sha(binary)
            if folder=='test':
                if name=='test_dummy_sparse':
                    memory=a.report.with_name(a.report.stem+'_memory.json')
                    subprocess.run([sys.executable,str(ROOT/'validation'/scripts[3]),'--executable',str(binary),
                                    '--report',str(memory)],check=True)
                else:
                    p=subprocess.run([str(binary)],capture_output=True,text=True)
                    assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(name);print(a.profile,name,'PASS',flush=True)
    guards=[]
    for mode in ['unfitted','fractional','bad_index','weight_size','constant','seed','late_seed']:
        p=subprocess.run([str(work/'test_dummy_sparse.exe'),mode],capture_output=True,text=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(s in p.stderr for s in ['SIGFPE','Fortran runtime error','guard unexpectedly returned']),(mode,p.stdout,p.stderr)
        guards.append(mode)
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.dummy import DummyClassifier
    source=DummyClassifier().fit(np.empty((2,0)),csr_matrix(np.eye(2,dtype=int)))
    source.random_state=-1;late_seed_error=None
    try:source.predict(np.empty((1,0)))
    except ValueError as error:late_seed_error=dict(source_type=type(error).__name__,message=str(error))
    assert late_seed_error is not None
    evidence=dict(memory=dict(report=str(memory),sha256=sha(memory)))
    for key,script,driver in [('sparse',scripts[0],drivers[0]),('retained',scripts[1],drivers[1])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),'--report',str(report)],check=True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    subprocess.run([sys.executable,str(ROOT/'validation'/scripts[2]),'--executable',str(work/(drivers[2]+'.exe'))],check=True)
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,guards=guards,
        retained_guards=28,late_seed_source_error=late_seed_error,binaries_sha256=binaries,objects_sha256={str(obj):sha(obj)},inputs_sha256=frozen,evidence=evidence),indent=2)+'\n')
    print(a.profile,'Sparse DummyClassifier profile COMPLETE',flush=True)
if __name__=='__main__':main()
