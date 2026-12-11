"""Fresh checked and scoped optimized target-optional SFS validation and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,stat,subprocess,sys,tempfile
from build_sequential_unsupervised import build,ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
MODULES=['sklearn_sequential_unsupervised','sklearn_sequential_selection','sklearn_feature_selection','sklearn_feature_composition','sklearn_compose',
 'sklearn_frozen','sklearn_calibrated_classifier','sklearn_pipeline','sklearn_calibration','sklearn_search_adapters',
 'sklearn_matrix_models','sklearn_matrix_responses','sklearn_matrix_scorers','sklearn_metric_scorers','sklearn_scorers',
 'sklearn_search','sklearn_validation','sklearn']
DRIVERS=['reference_sequential_unsupervised_driver','reference_sequential_forests_driver','reference_sequential_weights_driver','reference_sequential_matrix_driver','reference_sequential_general_driver','reference_sequential_composition_driver']
GUARDS=dict(requires_y='supervised estimator requires a target',sparse_density='requires dense features',fit_weight='does not accept fitting weights',score_weight='does not accept scoring weights')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-package',action='store_true');ap.add_argument('--reference-cache',type=Path)
    args=ap.parse_args();package=read(OUT/'package_report.json') if args.reuse_package else build()
    assert package['status']=='passed' and len(package['tests'])==9 and len(package['guards'])==4
    assert all(sha(p)==h for p,h in package['inputs'].items())
    work=Path(package['workspace']).resolve();consumer=work/'consumer'
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-sequential-unsupervised-')
    archives=list((consumer/'build').rglob('libsequential-unsupervised-consumer.a'));assert len(archives)==1
    archive=archives[0];mods={p.stem:p for p in (consumer/'build').rglob('*.mod')};includes=sorted({p.parent for p in mods.values()})
    shim=work/'windows_locale_copy.o';inputs=dict(package['inputs'])
    for p in [Path(__file__),*[ROOT/'app'/(n+'.f90') for n in DRIVERS],*[ROOT/'validation'/('compare_sequential_'+n+'.py') for n in ['unsupervised','forests','weights','matrix','general','composition']]]:inputs[str(p)]=sha(p)
    caches=dict(forests=ROOT/'validation/results/sequential_forests/checked_forests/report.json',weights=ROOT/'validation/results/sequential_forests/checked_weights/report.json',matrix=ROOT/'validation/results/sequential_matrix/checked_matrix/report.json',general=ROOT/'validation/results/sequential_general/checked/reference_retry/report.json',composition=ROOT/'validation/results/sequential_composition/reference/report.json')
    if args.reference_cache:caches['unsupervised']=args.reference_cache.resolve()
    for p in caches.values():inputs[str(p)]=sha(p)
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
            print('Compiling eighteen affected optimized modules',flush=True)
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
                p=subprocess.run([str(folder/'test_sequential_unsupervised.exe'),case],env=env,capture_output=True,text=True)
                text=p.stdout+p.stderr;(OUT/(profile+'_'+case+'.log')).write_text(text)
                assert p.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text
                current['guards'].append(case)
        for label,driver in zip(['unsupervised','forests','weights','matrix','general','composition'],DRIVERS):
            destination=OUT/(profile+'_'+label)
            command=[sys.executable,ROOT/'validation'/('compare_sequential_'+label+'.py'),'--executable',folder/(driver+'.exe'),'--results-dir',destination]
            if label in caches:command+=['--reference-cache',caches[label]]
            run(command,profile+'_'+label)
            result=read(destination/'report.json');assert result['status']=='passed' and not result['failures']
            if label=='unsupervised':assert len(result['cases'])==762
            if label=='forests':assert len(result['cases'])==448 and len(result['matching_rejections'])==20
            if label=='matrix':assert len(result['cases'])==524
            if label=='weights':assert len(result['cases'])==560 and len(result['matching_rejections'])==16
            current['references'][label]=dict(cases=len(result['cases']),matching_rejections=len(result.get('matching_rejections',[])),report_sha256=sha(destination/'report.json'))
            if profile=='checked':caches[label]=destination/'report.json';inputs[str(caches[label])]=sha(caches[label])
            for path,h in result.get('source_hashes',{}).items():assert sha(path)==h;inputs[path]=h
            save()
        current['status']='passed';save();print(profile+': nine suites, four guards, target-optional and retained references PASS',flush=True)
    bad=read(caches['unsupervised']);bad['cases'][0]['input_sha256']='0'*64
    altered=work/'altered_cache.json';altered.write_text(json.dumps(bad));guard=work/'cache_guard'
    with (OUT/'cache_guard.log').open('w') as log:
        p=subprocess.run([sys.executable,str(ROOT/'validation/compare_sequential_unsupervised.py'),'--executable',str(work/'checked/reference_sequential_unsupervised_driver.exe'),'--results-dir',str(guard),'--reference-cache',str(altered)],env=env,stdout=log,stderr=subprocess.STDOUT)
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
    report.update(status='passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Workspace removed; retained evidence hashes PASS',flush=True)

if __name__=='__main__':main()
