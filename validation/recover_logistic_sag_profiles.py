"""Recover completed SAG evidence after external removal of temporary EXEs.

Relink and rerun every native test from retained coherent objects, preserve
completed Source audits, and finish the four remaining CV matrices. Missing
historical executables are recorded explicitly; their bytes are not verified.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,subprocess,sys,tempfile


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=a.directory.resolve();profile=a.profile
    previous=Path((out/(profile+'_workspace.txt')).read_text().strip())
    work=Path(tempfile.mkdtemp(prefix='fsklearn-logistic-sag-checks-'+profile+'-recovered-'))
    (out/(profile+'_recovered_workspace.txt')).write_text(str(work)+'\n')
    deps=root/'validation/results/logistic_liblinear/deps_fresh'
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    missing={}
    def historical(path,value):
        path=Path(path)
        if path.exists():assert sha(path)==value,path
        else:
            assert path.suffix.lower()=='.exe' and path.resolve().is_relative_to(Path(os.environ['TEMP']).resolve()),path
            missing[str(path.resolve())]=value
    def run(command,**kwargs):
        return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kwargs)
    def module(name):
        spec=importlib.util.spec_from_file_location(name,root/'validation'/(name+'.py'))
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
    old=module('check_logistic_newton_cg_profiles')
    build=module('check_logistic_sag_profiles')
    objects=[previous/(name+'.o') for name,_ in build.affected_modules(root)]
    assert all(p.is_file() for p in objects)
    # The independent fresh package report pins the implementation source files
    # before/after its build. Preserve that source identity when reusing objects.
    package=json.loads((out/'package.json').read_text())
    for path,value in package['inputs_sha256'].items():historical(path,value)
    tests=old.TESTS+['test_logistic_newton_cholesky','test_logistic_liblinear',
        'test_logistic_liblinear_clone','test_logistic_liblinear_wide','test_logistic_sag',
        'test_logistic_sag_state','test_logistic_sag_wide','test_logistic_sag_clone']
    assert len(tests)==50
    inputs=[p for folder in ['src','test','app','example','vendor','LICENSES']
        for p in (root/folder).rglob('*') if p.is_file() and p.suffix.lower() in {'.f90','.c','.h','.json','.toml','.md'}]
    inputs+=list((root/'validation').glob('*.py'))+objects+list(deps.iterdir())
    inputs+=[fc,Path(sys.executable),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',root/'fpm.toml']
    frozen={str(p):sha(p) for p in inputs if p.is_file()}
    (out/(profile+'_recovery_inputs.json')).write_text(json.dumps(frozen,indent=2)+'\n')
    audits={};native=[];binaries={}
    counts=dict(kernel=360,l2_estimators=324,l1_estimators=324,dual_estimators=324,
        l2_cv=288,l1_cv=288,dual_cv=288,retained_lbfgs=156,retained_cg=228,
        retained_wolfe=8,retained_warm=111,sag_kernel=468,sag_l2_base=381,
        saga_l2_base=381,saga_l1_base=381,saga_elasticnet_base=381,
        sag_none_base=381,saga_none_base=381)
    for key,count in counts.items():
        path=out/(profile+'_'+key+'.json');data=json.loads(path.read_text())
        assert data['configurations']==count
        expected=[269] if key=='l1_cv' else [147] if key=='retained_lbfgs' else []
        assert data['failures']==expected,(key,data['failures'])
        for p,value in data.get('inputs_sha256',{}).items():historical(p,value)
        audits[key]=dict(path=str(path),sha256=sha(path),failures=data['failures'])
    path=out/(profile+'_wide_memory.json');data=json.loads(path.read_text());assert data['passed']
    historical(previous/'test_logistic_liblinear_wide.exe',data['executable_sha256'])
    audits['wide_memory']=dict(path=str(path),sha256=sha(path),failures=[])
    for solver in ['sag','saga']:
        data=json.loads((out/(profile+'_'+solver+'_warm.json')).read_text())
        assert not data['failures']
        for p,value in data['inputs_sha256'].items():historical(p,value)
    for record in json.loads((out/'extra_clone.json').read_text()).values():
        for p,value in record['inputs_sha256'].items():historical(p,value)
    for p,value in json.loads((out/'extra_native.json').read_text())['inputs_sha256'].items():historical(p,value)
    for p,value in package['binaries_sha256'].items():historical(p,value)
    (out/(profile+'_external_missing.json')).write_text(json.dumps(missing,indent=2)+'\n')
    flags=['-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',
        '-I'+str(previous),'-I'+str(deps)]
    for folder,names in [('test',tests),('app',['reference_logistic_sag_cv_driver'])]:
        for name in names:
            exe=work/(name+'.exe')
            command=[fc,*flags,root/folder/(name+'.f90'),*objects,deps/'dependency.a',
                '-static-libgfortran',deps/'windows_locale_copy.o','-Wl,--wrap=setlocale','-o',exe]
            run(command,check=True);binaries[name]=dict(path=str(exe),sha256=sha(exe))
            if folder=='test':
                p=run([exe],capture_output=True,text=True)
                native.append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
                print(profile,name,p.returncode,flush=True);assert p.returncode==0,native[-1]
    jobs=[(solver+'_'+penalty+'_cv','compare_logistic_sag_cv.py',['--solver',solver,'--penalty',penalty])
        for solver,penalty in [('sag','l2'),('saga','l2'),('saga','l1')]]
    jobs.append(('saga_elastic_cv','compare_logistic_saga_elastic_cv.py',[]))
    for key,script,options in jobs:
        report=out/(profile+'_'+key+'.json')
        p=run([sys.executable,root/'validation'/script,'--executable',binaries['reference_logistic_sag_cv_driver']['path'],
            '--report',report,*options])
        data=json.loads(report.read_text());assert p.returncode==int(bool(data['failures']))
        audits[key]=dict(path=str(report),sha256=sha(report),failures=data['failures'])
    assert frozen=={p:sha(p) for p in frozen},'recovery validation inputs changed'
    result=dict(profile=profile,native=native,binaries=binaries,audits=audits,inputs_sha256=frozen,
        objects_sha256={str(p):sha(p) for p in objects},externally_missing_executables=missing,
        strict_parity=not any(t['failures'] for t in audits.values()),
        scope='50 native tests relinked from retained coherent objects; completed Source reports retained with missing historical EXEs explicit; four CV matrices newly run')
    (out/(profile+'.json')).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
