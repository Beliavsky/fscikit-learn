"""Freeze and verify paired CSR arithmetic and retained pairwise measures."""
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
    modules=['sklearn_paired_sparse','sklearn_pairwise_measures']
    tests=['test_paired_sparse','test_pairwise_measures','test_pairwise_chunks','test_pairwise_reductions']
    drivers=['reference_paired_sparse_driver','reference_pairwise_measures_driver']
    scripts=['compare_paired_sparse.py','compare_pairwise_measures.py','check_paired_sparse_memory.py']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[*[ROOT/'src'/(n+'.f90') for n in modules],*[ROOT/'test'/(n+'.f90') for n in tests],
           *[ROOT/'app'/(n+'.f90') for n in drivers],*[ROOT/'validation'/n for n in scripts],Path(__file__),c,*a.deps.glob('*')]
    frozen={str(p):sha(p) for p in paths}
    base=['-ffree-line-length-none','-I'+str(work.resolve()),'-I'+str(a.deps.resolve()),'-J'+str(work.resolve())]
    check=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=check if a.profile=='checked' else ['-O3','-funroll-loops']
    objects=[]
    for name in modules:
        obj=work/(name+'.o');objects.insert(0,obj)
        subprocess.run([str(c),*base,*scoped,'-c',str(ROOT/'src'/(name+'.f90')),'-o',str(obj)],check=True)
    binaries={};native=[]
    for folder,names in [('test',tests),('app',drivers)]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(c),*base,*check,str(ROOT/folder/(name+'.f90')),*[str(p) for p in objects],
                            str(a.deps.resolve()/'dependency.a'),'-static-libgfortran','-o',str(binary)],check=True)
            binaries[name]=sha(binary)
            if folder=='test':
                if name=='test_paired_sparse':
                    memory=a.report.with_name(a.report.stem+'_memory.json')
                    subprocess.run([sys.executable,str(ROOT/'validation'/scripts[2]),'--executable',str(binary),
                                    '--report',str(memory)],check=True)
                else:
                    p=subprocess.run([str(binary)],capture_output=True,text=True)
                    assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(name);print(a.profile,name,'PASS',flush=True)
    guards=[]
    for mode in ['empty','features','samples','nan','inf','index','pointer','dense_nan']:
        p=subprocess.run([str(work/'test_paired_sparse.exe'),mode],capture_output=True,text=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(s in p.stderr for s in ['SIGFPE','Fortran runtime error','guard unexpectedly returned']),(mode,p.stdout,p.stderr)
        guards.append(mode)
    evidence=dict(memory=dict(report=str(memory),sha256=sha(memory)))
    for key,script,driver in [('raw',scripts[0],drivers[0]),('retained',scripts[1],drivers[1])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),'--report',str(report)],check=True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,guards=guards,
        binaries_sha256=binaries,objects_sha256={str(p):sha(p) for p in objects},inputs_sha256=frozen,evidence=evidence),indent=2)+'\n')
    print(a.profile,'Paired CSR profile COMPLETE',flush=True)
if __name__=='__main__':main()
