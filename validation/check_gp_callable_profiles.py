"""Validate Callable Gaussian-process optimizers using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/gp_callable/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-gp-callable-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_gp_optimizer_interfaces','sklearn_gp_classification','sklearn_gaussian_process']
    tests=['test_gp_callable','test_gp_kernels','test_gp_kernel_models','test_gp_classification','test_gpr_optimizer','test_gpr_multioutput','test_gp_sampling']
    drivers=['reference_gp_callable_driver','reference_gpr_advanced_driver','reference_gp_classification_driver','reference_gp_kernels_driver','reference_gp_sampling_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/gp_callable_optimizer.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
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
    for folder,names in [('test',tests),('example',['gp_callable_optimizer']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    guards={'unset_reg':'GP optimizer callback is unset','unset_classifier':'GPC optimizer callback is unset',
            'unallocated_reg':'GP optimizer callback did not allocate theta','unallocated_classifier':'GPC optimizer callback did not allocate theta',
            'shape_reg':'GP optimizer callback theta length mismatch','shape_classifier':'GPC optimizer callback theta length mismatch'}
    for mode,message in guards.items():
        p=run([result['binaries']['test_gp_callable']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,expected=message,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and message in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    report=a.report.with_name(a.report.stem+'_callbacks.json')
    p=run([sys.executable,root/'validation/compare_gp_callable.py','--executable',result['binaries'][drivers[0]]['path'],'--report',report])
    assert p.returncode==0
    result['audits']['callbacks']=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    legacy_profile='checked' if a.profile=='checked' else 'release'
    for key,driver in zip(['gpr_advanced','gp_classification','gp_kernels','gp_sampling'],drivers[1:]):
        p=run([sys.executable,root/'validation'/('compare_'+key+'.py'),'--executable',result['binaries'][driver]['path'],'--profile',legacy_profile])
        assert p.returncode==0,key
        reports=[root/'validation/results'/(key+'_'+legacy_profile+'.json')]
        invalid=root/'validation/results'/(key+'_invalid_'+legacy_profile+'.json')
        if invalid.exists():reports.append(invalid)
        result['audits'][key]=[]
        for original in reports:
            target=a.report.with_name(a.report.stem+'_'+original.name)
            shutil.copy2(original,target)
            result['audits'][key].append(dict(path=str(target.resolve()),sha256=sha(target),returncode=p.returncode))
        save()
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
