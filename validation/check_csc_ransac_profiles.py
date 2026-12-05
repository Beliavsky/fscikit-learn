"""Checked/scoped-O3 CSC RANSAC and facade regression builds with checkpoints."""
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
    tests=['test_linear', 'test_coordinate_paths', 'test_sparse_coordinate_paths', 'test_coordinate_cv', 'test_positive_linear', 'test_positive_composition', 'test_model_selection_features', 'test_recursive_selection', 'test_sequential_selection', 'test_pipeline', 'test_pipeline_matrix', 'test_pipeline_supervised', 'test_selection', 'test_huber_controls', 'test_glm_lbfgs', 'test_bayesian_ridge_controls', 'test_ridge_estimator_solvers', 'test_sparse_model_fit', 'test_sparse_model_matrix', 'test_sparse_model_partial', 'test_coordinate_estimators', 'test_coordinate_composition', 'test_coordinate_cv_paths', 'test_coordinate_cv_composition','test_coordinate_cv_splits','test_multitask_cv_splits','test_csc_huber','test_csc_ransac','test_ransac_controls','test_robust_regression','test_bagging','test_bagging_boosting']
    inputs=[*[root/'src'/(n+'.f90') for n in ['sklearn_linear_model','sklearn_model_selection_features']],root/'app/reference_csc_ransac_driver.f90',
        root/'example/csc_ransac.f90',root/'LICENSE',root/'LICENSES/NetworkX-LICENSE.txt',root/'LICENSES/scikit-learn-COPYING',
        root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable),*deps.iterdir()]
    inputs+=[root/'app/reference_ransac_controls_driver.f90',root/'validation/results/csc_ransac/baseline_reference.json',root/'validation/results/csc_ransac/baseline_build.json']
    inputs+=[root/'test'/(name+'.f90') for name in tests]+list((root/'validation').glob('*.py'))
    frozen={str(p):sha(p) for p in inputs if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],audits={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(command,**kw):return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kw)
    save();objects=[]
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    for name in ['sklearn_linear_model','sklearn_model_selection_features']:
        obj=work/(name+'.o');mode=['-O3','-funroll-loops'] if a.profile=='optimized' and name in {'sklearn_linear_model','sklearn_model_selection_features'} else checked
        run([fc,*flags,*mode,'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('app',['reference_csc_ransac_driver']),('example',['csc_ransac'])]:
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
    p=run([sys.executable,root/'validation/compare_csc_ransac.py','--executable',result['binaries']['reference_csc_ransac_driver']['path'],
        '--report',reference]);data=json.loads(reference.read_text())
    result['audits']['reference']=dict(path=str(reference.resolve()),sha256=sha(reference),failures=data['failures']);save()
    assert p.returncode==0 and not data['failures']

    prior=a.report.with_name(a.report.stem+'_prior_reference.json')
    exe=work/'reference_ransac_controls_driver.exe'
    run([fc,*flags,*checked,root/'app/reference_ransac_controls_driver.f90',*objects,deps/'dependency.a',deps/'windows_locale_copy.o',
        '-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
    result['binaries']['reference_ransac_controls_driver']=dict(path=str(exe),sha256=sha(exe));save()
    p=run([sys.executable,root/'validation/compare_ransac_controls.py','--executable',exe,'--report',prior])
    data=json.loads(prior.read_text());failures=[i for i,record in enumerate(data['records']) if record['differences']]
    result['audits']['prior_reference']=dict(path=str(prior.resolve()),sha256=sha(prior),returncode=p.returncode,failures=failures);save()
    baseline=json.loads((root/'validation/results/csc_ransac/baseline_reference.json').read_text())
    expected=[i for i,record in enumerate(baseline['records']) if record['differences']]
    assert failures==expected and data['native_fit_failures']==baseline['native_fit_failures']
    assert all(data['records'][i]['case']['threshold']==0 and data['records'][i]['case']['min_real']==1 for i in failures)
    assert frozen=={p:sha(p) for p in frozen},'CSC RANSAC validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
