"""Validate Persistent SVC/NuSVC class weights using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/svm_class_weight/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-svm-class-weight-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_nu_classification','sklearn_svm','sklearn_search_adapters']
    tests=['test_svm_class_weight','test_callable_classifiers','test_callable_svm','test_kernel_ridge_extended','test_svm_iteration_controls','test_nusvc','test_nusvc_sparse','test_nusvc_precomputed','test_svm','test_svc_weighted','test_svc_sparse','test_svc_precomputed','test_svc_probability','test_nusvc_probability','test_svm_regression','test_one_class_svm','test_kernel_svm_sparse','test_svr_libsvm','test_nusvr_libsvm','test_oneclass_libsvm','test_nusvc_composition','test_calibration_csr','test_dense_svm_gamma','test_sparse_svm_gamma']
    drivers=['reference_svm_class_weight_driver','reference_callable_classifier_driver','reference_callable_svm_driver','reference_svm_iteration_driver','reference_svr_libsvm_driver','reference_nusvr_libsvm_driver','reference_oneclass_libsvm_driver','reference_svc_weighted_driver','reference_svc_sparse_driver','reference_nusvc_libsvm_driver','reference_nusvc_sparse_driver','reference_svc_probability_driver','reference_nusvc_probability_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/svm_class_weight.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
    frozen={str(p.resolve()):sha(p) for p in files if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],guards=[],audits={},retained_objects={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(cmd,**kw):return subprocess.run(list(map(str,cmd)),stdin=subprocess.DEVNULL,**kw)
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    objects=[];save()
    for name in modules:
        obj=work/(name+'.o')
        run([fc,*flags,*(checked if a.profile=='checked' else ['-O3','-funroll-loops']),'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj)
        retained=a.report.parent/'profile_artifacts'/a.profile;retained.mkdir(parents=True,exist_ok=True)
        for original in [obj,obj.with_suffix('.mod')]:
            target=retained/original.name;shutil.copy2(original,target)
            result['retained_objects'][str(original)]=dict(copy=str(target.resolve()),sha256=sha(target))
        save()
    for folder,names in [('test',tests),('example',['svm_class_weight']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    for mode in ['invalid_svc_mode','invalid_nu_mode','malformed','duplicate','unknown','mixed_unknown','legacy_conflict','nonfinite_model']:
        p=run([result['binaries']['test_svm_class_weight']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and 'fscikit-learn:' in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    reference_drivers=drivers[3:]
    for key,script,driver in [('weights','compare_svm_class_weight.py',drivers[0]),('classifiers','compare_callable_classifiers.py',drivers[1]),('callable','compare_callable_svm.py',drivers[2]),('iterations','compare_svm_iteration_controls.py',reference_drivers[0]),('svr','compare_svr_libsvm.py',reference_drivers[1]),('nusvr','compare_nusvr_libsvm.py',reference_drivers[2]),('oneclass','compare_oneclass_libsvm.py',reference_drivers[3]),('svc_dense','compare_svc_weighted.py',reference_drivers[4]),('svc_sparse','compare_svc_sparse.py',reference_drivers[5]),('nu_dense','compare_nusvc_libsvm.py',reference_drivers[6]),('nu_sparse','compare_nusvc_sparse.py',reference_drivers[7]),('svc_probability','compare_svc_probability.py',reference_drivers[8]),('nu_probability','compare_nusvc_probability.py',reference_drivers[9])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report])
        assert report.is_file(),key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save();assert p.returncode==0,key
        data=json.loads(report.read_text());assert not data.get('failures',data.get('gaps',[])),key
    for key,script,program in [('nu_guards','check_nusvc_libsvm.py','test_nusvc'),('svr_guards','check_svr_libsvm.py','test_svr_libsvm'),('nusvr_guards','check_nusvr_libsvm.py','test_nusvr_libsvm'),('one_guards','check_oneclass_libsvm.py','test_oneclass_libsvm')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][program]['path'],'--report',report]);assert p.returncode==0,key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    memory=a.report.with_name(a.report.stem+'_memory.json')
    p=run([sys.executable,root/'validation/check_svm_class_weight_memory.py','--executable',result['binaries']['test_svm_class_weight']['path'],'--report',memory]);assert p.returncode==0
    result['memory']=dict(path=str(memory.resolve()),sha256=sha(memory));save()
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
