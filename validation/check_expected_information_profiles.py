"""Checked/scoped optimized mixed-gamma expected information with frozen dependencies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def check_retained(root):
    old=subprocess.run(['git','show','33f9f22:src/sklearn_cluster_information_integer.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    first=old.index('  real(dp) function expected_counts(');last=old.index('  real(dp) function expected_int64(',first)
    wrapper="""  real(dp) function expected_counts(a,b,n) result(value)
    integer(int64), intent(in) :: a(:),b(:)
    integer, intent(in) :: n
    value=expected_information_counts(a,b,n)
  end function
"""
    expected=(old[:first]+wrapper+old[last:]).replace('  use sklearn_common, only: dp,require\n',
        '  use sklearn_common, only: dp,require\n  use sklearn_expected_information,only:expected_information_counts\n',1)
    assert expected==(root/'src/sklearn_cluster_information_integer.f90').read_text(),'unrelated integer backend calculations changed'
    for name in ['sklearn_cluster_information','sklearn_metrics','sklearn_rand_scores','sklearn_cluster_metrics_core','sklearn_mutual_information_score','sklearn_mutual_info']:
        old=subprocess.run(['git','show','33f9f22:src/'+name+'.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
        assert old==(root/'src'/(name+'.f90')).read_text(),name+' changed'
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.report.resolve().parent/a.report.stem;work.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();retained=check_retained(root)
    tests=['test_expected_information','test_cluster_label_counts','test_cluster_decomposition','test_scorers',
           'test_cluster_information','test_preprocessing_metrics','test_mutual_info']
    drivers=['reference_expected_information_driver','reference_cluster_information_driver']
    scripts=['compare_expected_information.py','compare_cluster_information.py','check_expected_information_kernels.py','check_expected_information_memory.py']
    files=[root/'src/sklearn_mutual_information_score.f90',root/'src/sklearn_mutual_info.f90',root/'src/sklearn_metrics.f90',root/'src/sklearn_cluster_information.f90',root/'src/sklearn_cluster_information_integer.f90',root/'src/sklearn_expected_information.f90',root/'src/sklearn_expected_information_math.c',
           root/'src/sklearn_cluster_metrics_core.f90',root/'src/sklearn_rand_scores.f90',*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(driver+'.f90') for driver in drivers],
           *[root/'validation'/n for n in scripts],root/'validation/compare_rand_scores.py',Path(__file__).resolve(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
           root/'LICENSES/scipy-cephes-gamma-BSD',root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',fc,fc.parent/'gcc.exe',*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    cobj=work/'runtime.o'
    subprocess.run([str(fc.parent/'gcc.exe'),'-std=c99','-Wall','-Wextra','-Werror','-O2','-c',str(root/'src/sklearn_expected_information_math.c'),'-o',str(cobj)],stdin=subprocess.DEVNULL,check=True)
    objects=[cobj]
    for module in ['sklearn_expected_information','sklearn_cluster_information_integer']:
        obj=work/(module+'.o')
        subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],
                       stdin=subprocess.DEVNULL,check=True);objects.insert(0,obj)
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
    for key,script in zip(['source','legacy','kernels','memory'],scripts):
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        args=['--deps',str(deps),'--profile',a.profile] if key=='kernels' else ['--executable',binaries[drivers[1 if key=='legacy' else 0]]['path']]
        subprocess.run([sys.executable,str(root/'validation'/script),*args,'--report',str(report)],stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(obj):sha(obj) for obj in objects},retained_sources_verified=retained),indent=2)+'\n')
    print(a.profile,'Expected-information profile COMPLETE',flush=True)


if __name__=='__main__':main()
