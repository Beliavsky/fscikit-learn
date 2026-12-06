"""Validate Mixed-storage FunctionTransformer using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/function_mixed/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-function-mixed-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_function_transformer']
    tests=['test_function_mixed','test_function_mixed_clones','test_function_csr','test_function_csr_clones','test_function_transformer','test_column_transformer','test_feature_union','test_transformed_target','test_pipeline','test_frozen']
    drivers=['reference_function_mixed_driver','reference_function_csr_driver','reference_function_transformer_driver','reference_composition_driver','reference_transformed_target_driver']
    helpers=['reference_transform_functions','reference_composition_models']
    files=[*[root/'app'/(n+'.f90') for n in helpers],*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/function_mixed.f90',root/'example/function_csr.f90',root/'example/feature_composition.f90',root/'example/transformed_targets.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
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
    for name in helpers:
        obj=work/(name+'.o')
        run([fc,*flags,*checked,'-c',root/'app'/(name+'.f90'),'-o',obj],check=True)
        objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
    for folder,names in [('test',tests),('example',['function_mixed','function_csr','feature_composition','transformed_targets']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    guards={'forward_route':'FunctionTransformer use transform_to_csr','inverse_route':'FunctionTransformer use inverse_to_dense',
            'ambiguous_dense':'FunctionTransformer dense forward callbacks are ambiguous','ambiguous_sparse':'FunctionTransformer CSR forward callbacks are ambiguous',
            'ambiguous_inverse_dense':'FunctionTransformer dense inverse callbacks are ambiguous','ambiguous_inverse_sparse':'FunctionTransformer CSR inverse callbacks are ambiguous',
            'roundtrip_storage':'FunctionTransformer inverse roundtrip storage differs','accept':'FunctionTransformer validated sparse input requires accept_sparse',
            'unset_ds':'FunctionTransformer dense-to-CSR forward callback is unset','unset_sd':'FunctionTransformer CSR-to-dense forward callback is unset'}
    for mode,message in guards.items():
        p=run([result['binaries']['test_function_mixed']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,expected=message,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and message in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    for key,script,driver in [('mixed','compare_function_mixed.py',drivers[0]),('csr','compare_function_csr.py',drivers[1])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report])
        assert p.returncode==0,key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    legacy_profile='checked' if a.profile=='checked' else 'release'
    for key,script,driver in [('dense','compare_function_transformer.py',drivers[2]),
            ('columns','compare_column_transformer.py',drivers[3]),('union','compare_feature_union.py',drivers[3]),
            ('target','compare_transformed_target.py',drivers[4])]:
        command=[sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--profile',legacy_profile]
        if key=='target':
            report=a.report.with_name(a.report.stem+'_target.json');command+=['--report',report]
        p=run(command);assert p.returncode==0,key
        if key!='target':
            stem={'dense':'function_transformer','columns':'column_transformer','union':'feature_union'}[key]
            original=root/'validation/results'/(stem+'_'+legacy_profile+'.json')
            report=a.report.with_name(a.report.stem+'_'+key+'.json');shutil.copy2(original,report)
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    report=a.report.with_name(a.report.stem+'_memory.json')
    p=run([sys.executable,root/'validation/check_function_csr_memory.py','--executable',result['binaries']['test_function_csr']['path'],'--report',report])
    assert p.returncode==0
    result['memory']=dict(path=str(report.resolve()),sha256=sha(report));save()
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
