"""Validate CSR calibration and source sigmoid fitting using a frozen real-package snapshot."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work-dir',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    deps=root/'validation/results/calibration_csr/deps_fresh'
    work=a.work_dir.resolve()
    assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-calibration-csr-')
    work.mkdir(exist_ok=True)
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules=['sklearn_calibrated_classifier']
    tests=['test_calibration_csr','test_nusvc_composition','test_isotonic','test_calibrated','test_calibrated_boosting','test_discrete_calibration','test_frozen','test_pipeline','test_pipeline_classification','test_voting','test_search','test_multiclass','test_sparse_multiclass','test_svc_probability','test_nusvc_probability']
    drivers=['reference_calibration_csr_driver','reference_nusvc_composition_driver','reference_calibrated_driver','reference_calibrated_boosting_driver']
    files=[*root.glob('src/*.f90'),*[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],root/'example/calibration_csr.f90',*root.glob('validation/*.py'),*deps.iterdir(),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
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
    for folder,names in [('test',tests),('example',['calibration_csr']),('app',drivers)]:
        for name in names:
            source=root/folder/(name+'.f90');assert source.is_file(),source
            exe=work/(name+'.exe')
            run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
            result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
            if folder!='app':
                p=run([exe],capture_output=True,text=True)
                result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
    memory=a.report.with_name(a.report.stem+'_memory.json')
    p=run([sys.executable,root/'validation/check_calibration_csr_memory.py','--executable',result['binaries']['test_calibration_csr']['path'],'--report',memory])
    result['memory']=dict(path=str(memory.resolve()),sha256=sha(memory));save();assert p.returncode==0
    for mode in ['unsupported','invalid_csr','bad_weight','nonsquare','isotonic_nan']:
        p=run([result['binaries']['test_calibration_csr']['path'],mode],capture_output=True,text=True)
        record=dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
        assert p.returncode and 'fscikit-learn:' in p.stdout and not any(x in p.stderr for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
    for key,script,driver in [('csr','compare_calibration_csr.py',drivers[0]),('composition','compare_nusvc_composition.py',drivers[1]),('calibrated','compare_calibrated.py',drivers[2]),('boosting','compare_calibrated_boosting.py',drivers[3])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json');extra=['--report',report]
        if key=='calibrated':
            directory=a.report.parent/(a.report.stem+'_'+key);extra=['--results-dir',directory];report=directory/'calibrated.json'
        if key=='boosting':extra+=['--profile',a.profile]
        p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],*extra])
        assert report.is_file(),key
        result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report),returncode=p.returncode);save()
        if key=='csr':
            data=json.loads(report.read_text());assert p.returncode==bool(data['failures'])
            assert set(data['failures'])=={r['case'] for r in data['label_gap_certificates']}
        else:assert p.returncode==0,key
    assert frozen=={p:sha(p) for p in frozen},'Validation inputs changed'
    result['status']='complete_with_label_gaps' if json.loads(Path(result['audits']['csr']['path']).read_text())['failures'] else 'complete';save()


if __name__=='__main__':main()
