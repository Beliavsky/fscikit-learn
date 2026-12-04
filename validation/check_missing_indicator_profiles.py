"""Check MissingIndicator storage policies and retained KNN behavior with frozen dependencies."""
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
    modules=['sklearn_missing_indicator','sklearn_knn_impute']
    tests=['test_missing_indicator_csr','test_knn_callbacks','test_knn_impute','test_simple_imputer',
           'test_feature_union','test_column_transformer','test_frozen','test_pipeline']
    drivers=['reference_missing_indicator_driver','reference_knn_callback_driver','reference_knn_impute_driver']
    scripts=['compare_missing_indicator_csr.py','compare_knn_callbacks.py','compare_knn_impute.py',
             'check_missing_indicator_guards.py','check_missing_indicator_memory.py']
    files=[*[root/'src'/(n+'.f90') for n in modules],*[root/'test'/(n+'.f90') for n in tests],
           *[root/'app'/(n+'.f90') for n in drivers],*[root/'validation'/n for n in scripts],Path(__file__).resolve(),
           root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',root/'LICENSES/scikit-learn-COPYING',fc,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    objects=[]
    for module in modules:
        obj=work/(module+'.o')
        subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],stdin=subprocess.DEVNULL,check=True)
        objects.insert(0,obj)
    binaries={};native=[]
    for folder,names in [('test',tests),('app',drivers)]:
        for name in names:
            exe=work/(name+'.exe')
            subprocess.run([str(fc),*flags,*checked,str(root/folder/(name+'.f90')),*map(str,objects),str(deps/'dependency.a'),
                            '-static-libgfortran',str(deps/'windows_locale_copy.o'),'-Wl,--wrap=setlocale','-o',str(exe)],
                            stdin=subprocess.DEVNULL,check=True)
            binaries[name]=dict(path=str(exe),sha256=sha(exe))
            if folder=='test':
                p=subprocess.run([str(exe)],stdin=subprocess.DEVNULL,text=True,capture_output=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(dict(program=name,passed=True,stdout=p.stdout,stderr=p.stderr))
                print(a.profile,name,'PASS',flush=True)
    evidence={}
    for key,script,binary in [('indicator',scripts[0],drivers[0]),('knn_callbacks',scripts[1],drivers[1]),
                              ('retained',scripts[2],drivers[2]),('guards',scripts[3],'test_missing_indicator_csr'),
                              ('memory',scripts[4],'test_missing_indicator_csr')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[binary]['path'],
                        '--report',str(report),*(['--workers','4'] if key in ['indicator','knn_callbacks'] else [])],
                       stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects}),indent=2)+'\n')
    print(a.profile,'MissingIndicator profile COMPLETE',flush=True)


if __name__=='__main__':main()
