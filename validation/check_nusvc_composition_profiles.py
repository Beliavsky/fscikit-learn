"""Validate kernel-classifier composition using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/nusvc_composition/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-nusvc-composition-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_isotonic','sklearn_nu_classification','sklearn_svm','sklearn_base_dispatch','sklearn_multiclass','sklearn_voting','sklearn_calibrated_classifier','sklearn_search_adapters']
    tests=['test_nusvc_composition','test_isotonic','test_nusvc','test_nusvc_probability','test_svc_probability','test_calibrated','test_calibrated_boosting','test_discrete_calibration','test_voting','test_search','test_multiclass','test_sparse_multiclass','test_discrete_multiclass','test_multiclass_boosting','test_weighted_linear_multiclass','test_matrix_search']
    drivers=['reference_nusvc_composition_driver','reference_isotonic_kernel_driver','reference_calibrated_driver','reference_voting_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/nusvc_composition.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
    frozen={str(p.resolve()):sha(p) for p in files if p.is_file()}
    result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],guards=[],audits={})
    def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
    def run(cmd,**kw):return subprocess.run(list(map(str,cmd)),stdin=subprocess.DEVNULL,**kw)
    flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    objects=[];save()
    for name in modules:
        obj=work/(name+'.o')
        run([fc,*flags,*(checked if a.profile=='checked' else ['-O3','-funroll-loops']),'-c',root/'src'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('example',['nusvc_composition']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    for mode in ['prefit_unfitted','invalid_param','streaming','ovo_ties_predict','soft_no_proba']:
        p=run([result['binaries']['test_nusvc_composition']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and 'fscikit-learn:' in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    for key,script,driver in [('composition','compare_nusvc_composition.py',drivers[0]),('isotonic','compare_isotonic_kernel.py',drivers[1]),('calibrated','compare_calibrated.py',drivers[2]),('voting','compare_voting.py',drivers[3])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        extra=['--report',report]
        if key in ['calibrated','voting']:
            directory=a.report.parent/(a.report.stem+'_'+key)
            extra=['--results-dir',directory]
            report=directory/(key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],*extra])
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report));save();assert p.returncode==0,key
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
