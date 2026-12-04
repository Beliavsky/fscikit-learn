"""Audit KNNImputer with frozen package dependencies in checked/scoped O3 builds."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.report.resolve().parent/a.report.stem;work.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests=['test_knn_callbacks','test_knn_impute','test_simple_imputer','test_feature_union',
           'test_column_transformer','test_frozen','test_pipeline']
    tests=[n for n in tests if (root/'test'/(n+'.f90')).exists()]
    drivers=['reference_knn_callback_driver','reference_knn_impute_driver']
    scripts=['compare_knn_callbacks.py','compare_knn_impute.py','check_knn_callback_guards.py','check_knn_callback_memory.py']
    files=[root/'src/sklearn_knn_impute.f90',root/'src/sklearn_preprocessing.f90',
           *[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],
           *[root/'validation'/n for n in scripts],Path(__file__).resolve(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
           root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',fc,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    obj=work/'sklearn_knn_impute.o'
    subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src/sklearn_knn_impute.f90'),'-o',str(obj)],check=True)
    binaries={};native=[]
    for folder,names in [('test',tests),('app',drivers)]:
        for name in names:
            exe=work/(name+'.exe')
            subprocess.run([str(fc),*flags,*checked,str(root/folder/(name+'.f90')),str(obj),str(deps/'dependency.a'),
                            '-static-libgfortran',str(deps/'windows_locale_copy.o'),'-Wl,--wrap=setlocale','-o',str(exe)],check=True)
            binaries[name]=dict(path=str(exe),sha256=sha(exe))
            if folder=='test':
                p=subprocess.run([str(exe)],text=True,capture_output=True);assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(dict(program=name,passed=True,stdout=p.stdout,stderr=p.stderr))
                print(a.profile,name,'PASS',flush=True)
    evidence={}
    for key,script,binary in [('source',scripts[0],drivers[0]),('retained',scripts[1],drivers[1]),
                              ('guards',scripts[2],'test_knn_callbacks'),('memory',scripts[3],'test_knn_callbacks')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[binary]['path'],
                        '--report',str(report),*(['--workers','4'] if key=='source' else [])],check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(obj):sha(obj)}),indent=2)+'\n')
    print(a.profile,'KNN callback profile COMPLETE',flush=True)


if __name__=='__main__':main()
