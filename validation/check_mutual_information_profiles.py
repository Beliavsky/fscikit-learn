"""Checked/scoped optimized mutual information with frozen rebuilt dependencies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def check_retained(root):
    old=subprocess.run(['git','show','f7f7d77:src/sklearn_mutual_info.f90'],stdin=subprocess.DEVNULL,
                       capture_output=True,text=True,check=True).stdout
    first=old.index('  real(dp) function mutual_info_score(');last=old.index('  function r_regression(',first)
    expected=(old[:first]+old[last:]).replace('module sklearn_mutual_info\n',
        'module sklearn_mutual_info\n  use sklearn_mutual_information_score,only:mutual_info_score\n',1)
    assert expected==(root/'src/sklearn_mutual_info.f90').read_text(),'unrelated feature MI calculations changed'
    for module in ['sklearn_cluster_information','sklearn_cluster_metrics_core','sklearn_rand_scores']:
        old=subprocess.run(['git','show','f7f7d77:src/'+module+'.f90'],stdin=subprocess.DEVNULL,
                           capture_output=True,text=True,check=True).stdout
        assert old==(root/'src'/(module+'.f90')).read_text(),module+' changed'
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.report.resolve().parent/a.report.stem;work.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();retained=check_retained(root)
    tests=['test_mutual_information_score','test_mutual_info','test_univariate_selection','test_scorers',
           'test_cluster_information','test_preprocessing_metrics','test_rand_scores']
    driver='reference_mutual_information_score_driver'
    scripts=['compare_mutual_information_score.py','check_mutual_information_memory.py','check_mutual_information_arithmetic.py']
    files=[root/'src/sklearn_mutual_information_score.f90',root/'src/sklearn_mutual_info.f90',root/'src/sklearn_metrics.f90',root/'src/sklearn_cluster_information.f90',
           root/'src/sklearn_cluster_metrics_core.f90',root/'src/sklearn_rand_scores.f90',*[root/'test'/(n+'.f90') for n in tests],root/'app'/(driver+'.f90'),
           *[root/'validation'/n for n in scripts],root/'validation/compare_rand_scores.py',Path(__file__).resolve(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
           root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',fc,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    objects=[]
    for module in ['sklearn_mutual_information_score']:
        obj=work/(module+'.o')
        subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],
                       stdin=subprocess.DEVNULL,check=True);objects.insert(0,obj)
    binaries={};native=[]
    for folder,names in [('test',tests),('app',[driver])]:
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
    for key,script in zip(['source','memory','arithmetic'],scripts):
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        args=['--deps',str(deps),'--profile',a.profile] if key=='arithmetic' else ['--executable',binaries[driver]['path']]
        subprocess.run([sys.executable,str(root/'validation'/script),*args,'--report',str(report),
                        *(['--workers','4'] if key=='source' else [])],stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(obj):sha(obj) for obj in objects},retained_sources_verified=retained),indent=2)+'\n')
    print(a.profile,'Mutual-information profile COMPLETE',flush=True)


if __name__=='__main__':main()
