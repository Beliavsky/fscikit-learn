"""Fresh checked and scoped optimized explicit calibration plan validation and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,stat,subprocess,sys,tempfile
from build_calibration_bases import build,ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
MODULES=['sklearn_sgd','sklearn_calibration_bases','sklearn_calibrated_classifier','sklearn_calibration','sklearn']
DRIVERS=['reference_calibration_bases_driver','reference_calibration_csr_driver']
GUARDS=dict(empty_plan='calibration CV plan is empty',unallocated='CV indices are unallocated',empty_fold='CV fold is empty',index='CV index is out of range',partition='requires test folds to form a partition',margin='margin output requires all global classes')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-package',action='store_true');ap.add_argument('--reference-cache',type=Path)
    ap.add_argument('--finalize-only',action='store_true')
    args=ap.parse_args()
    if args.finalize_only:
        report=read(OUT/'report.json');inputs=report['inputs']
        snapshot=OUT/'validated_profile_checker.py';old_hash=inputs[str(Path(__file__))]
        assert sha(snapshot)==old_hash
        report['checker_provenance']=dict(profile_checker_snapshot=str(snapshot),profile_checker_sha256=old_hash,finalization_checker_sha256=sha(__file__),reason='Cache-negative-control executable path correction and audited finalization only')
        inputs[str(snapshot)]=old_hash;inputs[str(Path(__file__))]=sha(__file__)
        finalize(report,OUT/'checked_reference/report.json',Path(report['workspace']).resolve(),inputs)
        return
    package=read(OUT/'package_report.json') if args.reuse_package else build()
    assert package['status']=='passed' and len(package['tests'])==16 and len(package['guards'])==6
    assert all(sha(p)==h for p,h in package['inputs'].items())
    work=Path(package['workspace']).resolve();consumer=work/'consumer'
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-calibration-bases-')
    archives=list((consumer/'build').rglob('libcalibration-bases-consumer.a'));assert len(archives)==1
    archive=archives[0];mods={p.stem:p for p in (consumer/'build').rglob('*.mod')};includes=sorted({p.parent for p in mods.values()})
    shim=work/'windows_locale_copy.o';inputs=dict(package['inputs'])
    for p in [Path(__file__),*[ROOT/'app'/(n+'.f90') for n in DRIVERS],ROOT/'validation/compare_calibration_bases.py',ROOT/'validation/replay_calibration_csr.py',ROOT/'validation/compare_calibration_csr.py',ROOT/'validation/results/calibration_csr/checked_csr.json']:inputs[str(p)]=sha(p)
    for relative in ['_loss/_loss.pyx.tp','linear_model/_stochastic_gradient.py','linear_model/_sgd_fast.pyx.tp']:
        path=Path('C:/Programs/Python313/Lib/site-packages/sklearn')/relative;inputs[str(path)]=sha(path)
    reference=args.reference_cache.resolve() if args.reference_cache else None
    if reference:inputs[str(reference)]=sha(reference)
    report=dict(status='running',workspace=str(work),inputs=inputs,artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']),profiles={},optimized_modules=MODULES)
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def run(command,label):
        with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=str(OUT/(label+'.log')));save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        current=dict(status='running',tests=[],guards=[],references={});report['profiles'][profile]=current;save()
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
        if profile=='optimized':
            print('Compiling five affected optimized modules',flush=True)
            for name in MODULES:
                obj=folder/(name+'.o');run([FC,*flags,'-O3',*checked,'-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        for name in (TESTS if profile=='optimized' else [])+DRIVERS:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,*checked,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);current['tests'].append(name);save()
        if profile=='checked':current.update(tests=package['tests'],guards=package['guards'])
        else:
            for case,message in GUARDS.items():
                p=subprocess.run([str(folder/'test_calibration_plans.exe'),case],env=env,capture_output=True,text=True)
                text=p.stdout+p.stderr;(OUT/(profile+'_'+case+'.log')).write_text(text)
                assert p.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text
                current['guards'].append(case)
        destination=OUT/(profile+'_reference')
        command=[sys.executable,ROOT/'validation/compare_calibration_bases.py','--executable',folder/(DRIVERS[0]+'.exe'),'--results-dir',destination]
        if reference:command+=['--reference-cache',reference]
        run(command,profile+'_reference');result=read(destination/'report.json')
        assert result['status']=='passed' and len(result['cases'])==2080 and not result['failures']
        current['references']['plans']=dict(cases=2080,matching_rejections=len(result['matching_rejections']),report_sha256=sha(destination/'report.json'))
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        if profile=='checked':reference=destination/'report.json';inputs[str(reference)]=sha(reference)
        retained=OUT/(profile+'_retained')
        run([sys.executable,ROOT/'validation/replay_calibration_csr.py','--executable',folder/(DRIVERS[1]+'.exe'),'--results-dir',retained],profile+'_retained')
        old=read(retained/'report.json');assert old['status'] in ['passed','passed_with_retained_label_gaps'] and len(old['cases'])==1200 and not old['new_differences']
        current['references']['retained']=dict(cases=1200,label_gaps=old['failures'],report_sha256=sha(retained/'report.json'));save()
        current['status']='passed';save();print(profile+': sixteen suites, six guards, explicit plans and retained references PASS',flush=True)
    finalize(report,reference,work,inputs)

def finalize(report,reference,work,inputs):
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-calibration-bases-')
    assert set(report['profiles'])=={'checked','optimized'}
    for name,profile in report['profiles'].items():
        assert profile['status']=='passed' and len(profile['tests'])==16 and len(profile['guards'])==6
        for kind,label in [('plans','reference'),('retained','retained')]:
            path=OUT/(name+'_'+label)/'report.json';result=read(path)
            assert sha(path)==profile['references'][kind]['report_sha256']
            assert result['status']=='passed' and not result['failures']
    assert all(sha(p)==h for p,h in inputs.items())
    bad=read(reference);bad['cases'][0]['input_sha256']='0'*64
    altered=work/'altered_cache.json';altered.write_text(json.dumps(bad));guard=work/'cache_guard'
    with (OUT/'cache_guard.log').open('w') as log:
        p=subprocess.run([sys.executable,str(ROOT/'validation/compare_calibration_bases.py'),'--executable',str(work/'checked'/(DRIVERS[0]+'.exe')),'--results-dir',str(guard),'--reference-cache',str(altered)],env=env,stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode and 'cache input mismatch' in (OUT/'cache_guard.log').read_text()
    assert not list(guard.glob('*_actual.txt'))
    report['cache_negative_control']='altered fixture hash rejected before native execution'
    assert all(sha(p)==h for p,h in inputs.items())
    assert all(sha(p)==h for p,h in report['artifacts'].items())
    assert all(sha(p)==v['sha256'] for p,v in report['binaries'].items())
    evidence=[p for p in OUT.rglob('*') if p.is_file() and p!=OUT/'report.json']
    report['evidence']={str(p):sha(p) for p in evidence};save()
    for p in [work,*work.parents,*work.rglob('*')]:assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,str(p)
    removed=sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    literal=str(work).replace("'","''")
    subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"],check=True)
    assert not work.exists() and all(sha(p)==h for p,h in report['evidence'].items())
    report.update(status='passed_with_retained_label_gaps' if any(v['references']['retained']['label_gaps'] for v in report['profiles'].values()) else 'passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Workspace removed; retained evidence hashes PASS',flush=True)

if __name__=='__main__':main()
