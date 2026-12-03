"""Compile and verify LabelBinarizer indicator paths with frozen dependencies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--sparse-targets',action='store_true')
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    work=a.report.with_suffix('');work.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests=['test_label_indicator','test_label_binarization','test_label_binarize','test_label_binarize_sparse']
    drivers=['reference_label_indicator_driver','reference_label_binarization_driver']
    if a.sparse_targets:
        tests.append('test_label_indicator_sparse');drivers.append('reference_label_indicator_sparse_driver')
    paths=[ROOT/'src/sklearn_label_binarization.f90',ROOT/'src/sklearn_label_binarize.f90',
           *[ROOT/'test'/(n+'.f90') for n in tests],*[ROOT/'app'/(n+'.f90') for n in drivers],
           Path(__file__),ROOT/'validation/compare_label_indicator.py',ROOT/'validation/compare_label_binarization.py',
           *a.deps.glob('*'),compiler]
    if a.sparse_targets:
        paths.extend([ROOT/'validation/compare_label_indicator_sparse.py',ROOT/'validation/compare_label_binarize_sparse.py'])
    frozen={str(p):sha(p) for p in paths}
    base=['-ffree-line-length-none','-I'+str(work.resolve()),'-I'+str(a.deps.resolve()),'-J'+str(work.resolve())]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    flags=checked if a.profile=='checked' else ['-O3','-funroll-loops']
    obj=work/'sklearn_label_binarization.o'
    subprocess.run([str(compiler),*base,*flags,'-c',str(paths[0]),'-o',str(obj)],check=True)
    native=[];binaries={}
    for folder,names in [('test',tests),('app',drivers)]:
        for name in names:
            exe=work/(name+'.exe')
            subprocess.run([str(compiler),*base,*checked,str(ROOT/folder/(name+'.f90')),str(obj),
                            str(a.deps.resolve()/'dependency.a'),'-static-libgfortran','-o',str(exe)],check=True)
            binaries[name]=sha(exe)
            if folder=='test':
                p=subprocess.run([str(exe)],capture_output=True,text=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(name);print(a.profile,name,'PASS',flush=True)
    guards=[]
    for mode in ['unfitted','multioutput','vector_fit','inverse_width','vector_inverse','empty','sparse_labels']:
        p=subprocess.run([str(work/'test_label_indicator.exe'),mode],capture_output=True,text=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(s in p.stderr for s in ['SIGFPE','Fortran runtime error','guard unexpectedly returned']),(mode,p.stdout,p.stderr)
        guards.append(mode)
    if a.sparse_targets:
        for mode in ['unfitted','one_column','nonindicator','continuous','vector_fit','bad_index','empty']:
            p=subprocess.run([str(work/'test_label_indicator_sparse.exe'),mode],capture_output=True,text=True)
            assert p.returncode and 'ERROR STOP' in p.stderr and not any(s in p.stderr for s in ['SIGFPE','Fortran runtime error','guard unexpectedly returned']),(mode,p.stdout,p.stderr)
            guards.append('sparse_'+mode)
    evidence={}
    suites=[('indicator','compare_label_indicator.py',drivers[0]),('retained','compare_label_binarization.py',drivers[1])]
    if a.sparse_targets:suites.insert(0,('sparse','compare_label_indicator_sparse.py',drivers[2]))
    for key,script,driver in suites:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),'--report',str(report)],check=True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,guards=guards,
        binaries_sha256=binaries,inputs_sha256=frozen,evidence=evidence),indent=2)+'\n')
    print(a.profile,'LabelBinarizer indicator profile COMPLETE',flush=True)
if __name__=='__main__':main()
