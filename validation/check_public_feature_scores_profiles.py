"""Checked/scoped-O3 Public feature scores and facade regression builds with checkpoints."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--work-dir',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];work=a.work_dir.resolve();deps=a.deps.resolve()
    work.mkdir(parents=True,exist_ok=True);a.report.parent.mkdir(parents=True,exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests=['test_preprocessing_metrics','test_pipeline','test_pipeline_matrix','test_pipeline_supervised','test_frozen','test_univariate_selection','test_recursive_selection','test_sequential_selection','test_sparse_variance','test_sparse_univariate','test_sparse_classification_selection','test_mutual_info','test_sparse_regression_selection','test_kbest_sparse','test_dense_classification_scores','test_validation','test_public_feature_scores']
    inputs=[*[root/'src'/(n+'.f90') for n in ['sklearn_mutual_info','sklearn_univariate_selection','sklearn_feature_selection']],root/'app/reference_public_feature_scores_driver.f90',
        root/'example/public_feature_scores.f90',root/'LICENSE',root/'LICENSES/NetworkX-LICENSE.txt',root/'LICENSES/scikit-learn-COPYING',
        root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable),*deps.iterdir()]
    inputs+=[root/'test'/(name+'.f90') for name in tests]+list((root/'validation').glob('*.py'))
    frozen={str(p):sha(p) for p in inputs if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],audits={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(command,**kw):return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kw)
    save();objects=[]
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    for name in ['sklearn_mutual_info','sklearn_univariate_selection','sklearn_feature_selection']:
        obj=work/(name+'.o');mode=['-O3','-funroll-loops'] if a.profile=='optimized' and name in {'sklearn_mutual_info','sklearn_univariate_selection','sklearn_feature_selection'} else checked
        run([fc,*flags,*mode,'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('app',['reference_public_feature_scores_driver']),('example',['public_feature_scores'])]:
        for name in names:
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,root/folder/(name+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o',
                '-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe));save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    reference=a.report.with_name(a.report.stem+'_reference.json')
    p=run([sys.executable,root/'validation/compare_public_feature_scores.py','--executable',result['binaries']['reference_public_feature_scores_driver']['path'],
        '--report',reference]);data=json.loads(reference.read_text())
    result['audits']['reference']=dict(path=str(reference.resolve()),sha256=sha(reference),failures=data['failures']);save()
    assert p.returncode==0 and not data['failures']
    assert frozen=={p:sha(p) for p in frozen},'Public feature scores validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
