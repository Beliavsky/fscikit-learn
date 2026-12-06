"""Validate Text vectorizer callbacks using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/text_callbacks/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-text-callbacks-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_hashing_text','sklearn_feature_extraction_text']
    tests=['test_text_callbacks','test_text','test_text_fixed','test_text_csr','test_hashing_vectorizer','test_unicode_text','test_text_accents','test_murmurhash']
    drivers=['reference_text_callbacks_driver','reference_hashing_vectorizer_driver','reference_text_csr_driver','reference_text_fixed_driver','reference_tfidf_csr_driver','text_csr_invalid_driver','text_fixed_invalid_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/text_callbacks.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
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
    for folder,names in [('test',tests),('example',['text_callbacks']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    for mode in ['analyzer_unset','accent_unset','token_unallocated','analyzer_unallocated','preprocess_utf8','accent_utf8','token_utf8','count_unset']:
        p=run([result['binaries']['test_text_callbacks']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and 'fscikit-learn:' in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    suites=[('callbacks','compare_text_callbacks.py',drivers[0]),('hashing','compare_hashing_vectorizer.py',drivers[1]),
            ('learned','compare_text_csr.py',drivers[2]),('fixed','compare_text_fixed.py',drivers[3]),('tfidf','compare_tfidf_csr.py',drivers[4]),
            ('csr_guards','check_text_csr_invalid.py',drivers[5]),('fixed_guards','check_text_fixed_invalid.py',drivers[6])]
    for key,script,driver in suites:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        command=[sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report]
        if key in ['hashing','learned','fixed','tfidf']:command+=['--profile',a.profile]
        p=run(command);assert report.is_file(),key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save();assert p.returncode==0,key
    memory=a.report.with_name(a.report.stem+'_memory.json')
    p=run([sys.executable,root/'validation/check_text_callbacks_memory.py','--executable',result['binaries']['test_text_callbacks']['path'],'--report',memory]);assert p.returncode==0
    result['memory']=dict(path=str(memory.resolve()),sha256=sha(memory));save()
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete';save()


if __name__=='__main__':main()
