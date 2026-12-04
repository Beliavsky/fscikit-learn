"""Checked/scoped optimized typed cluster information with frozen dependencies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def check_retained(root):
    old=subprocess.run(['git','show','5eca9e1:src/sklearn_cluster_information.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    current=(root/'src/sklearn_cluster_information.f90').read_text()
    first=current.index(' real(dp)function normalized_mutual_info_score(');last=current.index(' elemental integer(int64)function real_key(',first)
    restored=current[:first]+current[last:]
    first=restored.index(' use sklearn_cluster_information_integer,only:');last=restored.index(' use sklearn_cluster_metrics_core,',first)
    old_first=old.index(' use sklearn_cluster_information_integer,only:');old_last=old.index(' use sklearn_cluster_metrics_core,',old_first)
    restored=restored[:first]+old[old_first:old_last]+restored[last:]
    assert restored==old,'unrelated typed histogram calculations changed'
    old=subprocess.run(['git','show','5eca9e1:src/sklearn_metrics.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    first=old.index('  real(dp) function homogeneity_score(')
    expected=old[:first]+old[first:].replace('    integer, intent(in) :: y(:),p(:)','    class(*), intent(in) :: y(..),p(..)')
    assert expected==(root/'src/sklearn_metrics.f90').read_text(),'unrelated metric calculations changed'
    for name in ['sklearn_cluster_information_integer','sklearn_expected_information','sklearn_rand_scores','sklearn_cluster_metrics_core','sklearn_mutual_information_score','sklearn_mutual_info']:
        old=subprocess.run(['git','show','5eca9e1:src/'+name+'.f90'],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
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
    tests=['test_typed_cluster_information','test_cluster_label_counts','test_cluster_decomposition','test_scorers',
           'test_cluster_information','test_preprocessing_metrics','test_rand_scores']
    drivers=['reference_typed_cluster_information_driver','reference_cluster_information_driver']
    scripts=['compare_typed_cluster_information.py','compare_cluster_information.py','check_typed_cluster_memory.py']
    files=[root/'src/sklearn_mutual_information_score.f90',root/'src/sklearn_mutual_info.f90',root/'src/sklearn_metrics.f90',root/'src/sklearn_cluster_information.f90',root/'src/sklearn_cluster_information_integer.f90',
           root/'src/sklearn_cluster_metrics_core.f90',root/'src/sklearn_rand_scores.f90',*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(driver+'.f90') for driver in drivers],
           *[root/'validation'/n for n in scripts],root/'validation/compare_rand_scores.py',Path(__file__).resolve(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
           root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',fc,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    objects=[]
    for module in ['sklearn_cluster_information','sklearn_metrics']:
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
    for key,script,driver in [('source',scripts[0],drivers[0]),('legacy',scripts[1],drivers[1]),('memory',scripts[2],drivers[0])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],'--report',str(report),
                        *(['--workers','4'] if key=='source' else [])],stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(obj):sha(obj) for obj in objects},retained_sources_verified=retained),indent=2)+'\n')
    print(a.profile,'Typed-cluster-information profile COMPLETE',flush=True)


if __name__=='__main__':main()
