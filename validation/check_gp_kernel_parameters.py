"""Checked and scoped optimized Gaussian-process multioutput validation and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,stat,subprocess,sys,tempfile
from build_gp_kernel_parameters import build,ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
MODULES=['sklearn_gp_kernels','sklearn_parameter_space','sklearn_gp_search','sklearn_search_adapters']
DRIVERS=['reference_gp_kernel_parameters_driver','reference_gp_search_driver']
GUARDS=dict(wrong_columns='named bounds require two columns',wrong_rows='named bounds row count mismatch',reversed='lower bounds exceed upper bounds',child_leaf='leaf has no nested child',bounds_name='unknown GP length kernel bounds',matrix_type='parameter value must be a numeric matrix')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reuse-package',action='store_true');ap.add_argument('--reference-cache',type=Path)
    args=ap.parse_args()
    package=read(OUT/'package_report.json') if args.reuse_package else build()
    assert package['status']=='passed' and len(package['tests'])==len(TESTS) and len(package['guards'])==len(GUARDS)
    assert all(sha(p)==h for p,h in package['inputs'].items())
    work=Path(package['workspace']).resolve();consumer=work/'consumer'
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gp-kernel-parameters-')
    archives=list((consumer/'build').rglob('libgp-kernel-parameters-consumer.a'));assert len(archives)==1
    archive=archives[0];mods={p.stem:p for p in (consumer/'build').rglob('*.mod')};includes=sorted({p.parent for p in mods.values()})
    shim=work/'windows_locale_copy.o';inputs=dict(package['inputs'])
    for p in [Path(__file__),*[ROOT/'app'/(n+'.f90') for n in DRIVERS],ROOT/'validation/compare_gp_kernel_parameters.py',ROOT/'validation/compare_gp_search.py',ROOT/'validation/results/gp_search/source_reference/report.json']:inputs[str(p)]=sha(p)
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
            print('Compiling four affected optimized modules',flush=True)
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
                p=subprocess.run([str(folder/'test_gp_kernel_parameters.exe'),case],env=env,capture_output=True,text=True)
                text=p.stdout+p.stderr;(OUT/(profile+'_'+case+'.log')).write_text(text)
                assert p.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text
                current['guards'].append(case)
        destination=OUT/(profile+'_reference')
        command=[sys.executable,ROOT/'validation/compare_gp_kernel_parameters.py','--executable',folder/(DRIVERS[0]+'.exe'),'--results-dir',destination]
        if reference:command+=['--reference-cache',reference]
        run(command,profile+'_reference');result=read(destination/'report.json')
        assert result['status'] in ['passed','passed_with_bound_shape_guards'] and len(result['cases'])==824 and not result['failures']
        current['references']['discriminants']=dict(cases=824,matching_rejections=len(result['matching_rejections']),native_bound_shape_guards=len(result['native_bound_shape_guards']),report_sha256=sha(destination/'report.json'))
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        if profile=='checked':reference=destination/'report.json';inputs[str(reference)]=sha(reference)
        legacy=OUT/(profile+'_search')
        run([sys.executable,ROOT/'validation/compare_gp_search.py','--executable',folder/(DRIVERS[1]+'.exe'),'--results-dir',legacy,'--reference-cache',ROOT/'validation/results/gp_search/source_reference/report.json'],profile+'_search')
        old=read(legacy/'report.json');assert old['status'] in ['passed','passed_with_rank_ties'] and len(old['cases'])==192 and not old['failures']
        current['references']['search']=dict(cases=192,roundoff_rank_cases=len({c['case'] for c in old['roundoff_rank_certificates']}),report_sha256=sha(legacy/'report.json'))
        for path,h in old['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        current['status']='passed';save();print(f'{profile}: {len(TESTS)} suites, {len(GUARDS)} guards, 824 structural and 192 retained search cases PASS',flush=True)
    finalize(report,reference,work,inputs)

def finalize(report,reference,work,inputs):
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gp-kernel-parameters-')
    assert set(report['profiles'])=={'checked','optimized'}
    for name,profile in report['profiles'].items():
        assert profile['status']=='passed' and len(profile['tests'])==len(TESTS) and len(profile['guards'])==len(GUARDS)
        for kind,label in [('discriminants','reference'),('search','search')]:
            path=OUT/(name+'_'+label)/'report.json';result=read(path)
            assert sha(path)==profile['references'][kind]['report_sha256']
            assert result['status'] in ['passed','passed_with_bound_shape_guards','passed_with_rank_ties'] and not result['failures']
    assert all(sha(p)==h for p,h in inputs.items())
    bad=read(reference);bad['cases'][0]['input_sha256']='0'*64
    altered=work/'altered_cache.json';altered.write_text(json.dumps(bad));guard=work/'cache_guard'
    with (OUT/'cache_guard.log').open('w') as log:
        p=subprocess.run([sys.executable,str(ROOT/'validation/compare_gp_kernel_parameters.py'),'--executable',str(work/'checked'/(DRIVERS[0]+'.exe')),'--results-dir',str(guard),'--reference-cache',str(altered)],env=env,stdout=log,stderr=subprocess.STDOUT)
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
    report.update(status='passed_with_documented_adaptations',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Workspace removed; retained evidence hashes PASS',flush=True)

if __name__=='__main__':main()
