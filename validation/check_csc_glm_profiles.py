"""Checked/scoped-O3 CSC GLM and facade regression builds with checkpoints."""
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
    tests=['test_linear', 'test_coordinate_paths', 'test_sparse_coordinate_paths', 'test_coordinate_cv', 'test_positive_linear', 'test_positive_composition', 'test_model_selection_features', 'test_recursive_selection', 'test_sequential_selection', 'test_pipeline', 'test_pipeline_matrix', 'test_pipeline_supervised', 'test_selection', 'test_huber_controls', 'test_glm_lbfgs', 'test_bayesian_ridge_controls', 'test_ridge_estimator_solvers', 'test_sparse_model_fit', 'test_sparse_model_matrix', 'test_sparse_model_partial', 'test_coordinate_estimators', 'test_coordinate_composition', 'test_coordinate_cv_paths', 'test_coordinate_cv_composition','test_coordinate_cv_splits','test_multitask_cv_splits','test_csc_huber','test_csc_ransac','test_csc_glm','test_glm','test_glm_controls','test_glm_newton','test_tweedie_scores','test_ransac_controls','test_robust_regression','test_bagging','test_bagging_boosting']
    inputs=[*[root/'src'/(n+'.f90') for n in ['sklearn_glm_lbfgs','sklearn_glm_newton','sklearn_linear_model','sklearn_model_selection_features']],root/'app/reference_csc_glm_driver.f90',
        root/'example/csc_glm.f90',root/'LICENSE',root/'LICENSES/NetworkX-LICENSE.txt',root/'LICENSES/scikit-learn-COPYING',
        root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable),*deps.iterdir()]
    inputs+=[root/'app'/(name+'.f90') for name in ['reference_csc_glm_points_driver','reference_glm_gradient_driver','reference_glm_hessian_driver']]
    inputs+=[root/'test'/(name+'.f90') for name in tests]+list((root/'validation').glob('*.py'))
    frozen={str(p):sha(p) for p in inputs if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],audits={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(command,**kw):return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kw)
    save();objects=[]
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    for name in ['sklearn_glm_lbfgs','sklearn_glm_newton','sklearn_linear_model','sklearn_model_selection_features']:
        obj=work/(name+'.o');mode=['-O3','-funroll-loops'] if a.profile=='optimized' and name in {'sklearn_glm_lbfgs','sklearn_glm_newton','sklearn_linear_model','sklearn_model_selection_features'} else checked
        run([fc,*flags,*mode,'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('app',['reference_csc_glm_driver']),('example',['csc_glm'])]:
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
    p=run([sys.executable,root/'validation/compare_csc_glm.py','--executable',result['binaries']['reference_csc_glm_driver']['path'],
        '--report',reference]);data=json.loads(reference.read_text())
    result['audits']['reference']=dict(path=str(reference.resolve()),sha256=sha(reference),failures=data['failures']);save()
    assert p.returncode==0 and not data['failures']

    for name,comparator,audit in [('reference_csc_glm_points_driver','compare_csc_glm_points','points'),('reference_glm_gradient_driver','compare_glm_gradient','prior_gradient'),('reference_glm_hessian_driver','compare_glm_hessian','prior_hessian')]:
        report=a.report.with_name(a.report.stem+'_'+audit+'.json');exe=work/(name+'.exe')
        run([fc,*flags,*checked,root/'app'/(name+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o',
            '-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
        result['binaries'][name]=dict(path=str(exe),sha256=sha(exe));save()
        p=run([sys.executable,root/'validation'/(comparator+'.py'),'--executable',exe,'--report',report]);data=json.loads(report.read_text())
        result['audits'][audit]=dict(path=str(report.resolve()),sha256=sha(report));save()
        assert p.returncode==0 and not data.get('failed',data.get('failures',[]))
    assert frozen=={p:sha(p) for p in frozen},'CSC GLM validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
