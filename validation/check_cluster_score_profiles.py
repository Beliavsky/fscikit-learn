"""Check CH/DB scores and retained silhouette behavior with frozen dependencies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def check_extraction(root):
    old=subprocess.run(['git','show','88493cd:src/sklearn_silhouette.f90'],stdin=subprocess.DEVNULL,
                       capture_output=True,text=True,check=True).stdout
    first=old.index(' function integer_codes(');last=old.index(' integer(int64)function random_seed(',first)
    labels=old[first:last];start=old.index(' recursive real(dp)function numpy_sum(')
    stop=old.index(' real(dp)function reduced_value(',start);sums=old[start:stop]
    expected=old.replace(labels,'',1).replace(sums,'',1).replace(
        ' use sklearn_label_encoding,only:real_label_encoder,string_label_encoder\n use sklearn_feature_extraction,only:feature_string\n',
        ' use sklearn_cluster_metrics_core,only:integer_codes,encode_labels,numpy_sum\n')
    assert expected==(root/'src/sklearn_silhouette.f90').read_text(),'silhouette calculations changed'
    core=(root/'src/sklearn_cluster_metrics_core.f90').read_text()
    assert labels.replace('silhouette label','clustering label') in core and sums in core,'shared helper arithmetic changed'
    return hashlib.sha256((labels+sums).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];deps=a.deps.resolve()
    work=a.report.resolve().parent/a.report.stem;work.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();retained=check_extraction(root)
    modules=['sklearn_cluster_metrics_core','sklearn_silhouette','sklearn_cluster_scores']
    tests=['test_cluster_scores','test_silhouette','test_preprocessing_metrics','test_cluster_information',
           'test_pairwise_dispatch','test_pairwise_measures','test_pipeline']
    drivers=['reference_cluster_scores_driver','reference_silhouette_driver']
    scripts=['compare_cluster_scores.py','compare_silhouette.py','compare_pairwise_dispatch.py','compare_kernel_sparse.py',
             'check_silhouette_guards.py','check_silhouette_memory.py']
    files=[*[root/'src'/(n+'.f90') for n in modules],root/'src/sklearn_metrics.f90',
           *[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],
           *[root/'validation'/n for n in scripts],Path(__file__).resolve(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',
           root/'LICENSES/scikit-learn-COPYING',root/'LICENSES/numpy-COPYING',fc,*deps.glob('*')]
    frozen={str(p):sha(p) for p in files}
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if a.profile=='optimized' else checked
    flags=['-ffree-line-length-none','-I'+str(work),'-I'+str(deps),'-J'+str(work)];objects=[]
    for module in modules:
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
    for key,script,binary in [('scores',scripts[0],drivers[0]),('silhouette',scripts[1],drivers[1]),
                              ('guards',scripts[4],'test_silhouette'),('memory',scripts[5],'test_silhouette')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[binary]['path'],
                        '--report',str(report),*(['--workers','4'] if key in ['scores','silhouette'] else [])],
                       stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert nested.get('passed',True) and not nested.get('failures',[])
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    for b in binaries.values():assert sha(b['path'])==b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,evidence=evidence,binaries=binaries,
        native=native,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},
        retained_helpers_sha256=retained),indent=2)+'\n')
    print(a.profile,'Cluster-score profile COMPLETE',flush=True)


if __name__=='__main__':main()
