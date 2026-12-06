"""Validate Callable label diffusion using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/callable_diffusion/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-callable-diffusion-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_semi_supervised']
    tests=['test_callable_diffusion','test_sparse_label_diffusion','test_graph_learning','test_self_training','test_self_training_bases']
    drivers=['reference_callable_diffusion_driver','reference_sparse_label_diffusion_driver','reference_graph_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/callable_diffusion.f90',root/'example/sparse_label_diffusion.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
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
    for folder,names in [('test',tests),('example',['callable_diffusion','sparse_label_diffusion']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    guards={'unset_dense':'label diffusion dense callback is unset','unset_sparse':'label diffusion CSR callback is unset',
            'unset_ds':'label diffusion dense/CSR callback is unset','unset_sd':'label diffusion CSR/dense callback is unset',
            'empty':'label diffusion callback must return exactly one dense or CSR affinity',
            'both':'label diffusion callback must return exactly one dense or CSR affinity',
            'dense_shape':'label diffusion callback affinity shape mismatch','csr_shape':'label diffusion callback affinity shape mismatch',
            'query_shape':'label diffusion callback affinity shape mismatch'}
    for mode,message in guards.items():
        p=run([result['binaries']['test_callable_diffusion']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,expected=message,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and message in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    suites=[('callbacks','compare_callable_diffusion.py',drivers[0]),('sparse','compare_sparse_label_diffusion.py',drivers[1]),
            ('old_guards','check_sparse_label_diffusion_invalid.py','test_sparse_label_diffusion')]
    for key,script,driver in suites:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report])
        assert p.returncode==0,key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    legacy_profile='checked' if a.profile=='checked' else 'release'
    graph_folder=a.report.parent/('graph_'+a.profile);graph_folder.mkdir(exist_ok=True)
    p=run([sys.executable,root/'validation/compare_graph_algorithms.py','--executable',result['binaries'][drivers[2]]['path'],'--profile',legacy_profile,'--results-dir',graph_folder])
    assert p.returncode==0
    report=graph_folder/('graph_report_'+legacy_profile+'.json')
    result['audits']['graph']=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
    report=a.report.with_name(a.report.stem+'_memory.json')
    p=run([sys.executable,root/'validation/check_callable_diffusion_memory.py','--executable',result['binaries']['test_callable_diffusion']['path'],'--report',report])
    assert p.returncode==0
    result['memory']=dict(path=str(report.resolve()),sha256=sha(report));save()
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
