"""Audit kernel classifier composition evidence and narrowly scoped EXE cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/nusvc_composition'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda name:json.loads((out/name).read_text())
    early=load('early_cleanup_plan.json')
    plan=load('cleanup_plan.json') if a.after_cleanup else None
    removed={t['path']:t for t in (plan or early)['files']};reports={};summary={}
    def check(path,digest):
        p=Path(path).resolve();key=str(p)
        if key in removed:assert not p.exists() and removed[key]['sha256']==digest,key
        else:assert sha(p)==digest,key
    def remember(path):
        p=Path(path).resolve();reports[str(p)]=sha(p);return json.loads(p.read_text())
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for p,digest in package['inputs_sha256'].items():check(p,digest)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'fpm.toml',package['manifest_sha256']);check(consumer/'app/main.f90',package['example_copy_sha256'])
    for p,digest in package['binaries_sha256'].items():check(p,digest)
    snapshot=remember(out/'snapshot.json');assert len(snapshot)==289
    for original,item in snapshot.items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified'] and len(symbols['required_symbols'])==5
    check(symbols['archive'],symbols['archive_sha256'])
    provenance=remember(out/'reference_sources.json')
    for p,digest in provenance['sha256'].items():check(p,digest)
    baseline=remember(out/'attempt1/diagnostic.json');assert baseline['failures']==[390,391,398,399]
    modules=['sklearn_isotonic','sklearn_nu_classification','sklearn_svm','sklearn_base_dispatch','sklearn_multiclass','sklearn_voting','sklearn_calibrated_classifier','sklearn_search_adapters']
    for profile in ['checked','optimized']:
        data=remember(out/(profile+'.json'));assert data['status']=='complete' and len(data['native'])==17
        assert all(t['returncode']==0 for t in data['native']) and len(data['guards'])==5
        assert all(t['returncode']!=0 and 'fscikit-learn:' in t['stdout'] and not any(s in t['stderr'] for s in ['SIGFPE','SIGSEGV','Fortran runtime error']) for t in data['guards'])
        assert all(data['inputs_sha256'].get(item['copy'])==item['sha256'] for item in snapshot.values())
        for key in ['inputs_sha256','objects_sha256']:
            for p,digest in data[key].items():check(p,digest)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        for name in modules:
            obj=next(Path(p) for p in data['objects_sha256'] if Path(p).stem==name)
            check(obj.with_suffix('.mod'),sha(out/'deps_fresh'/(name+'.mod')))
        audits={};assert set(data['audits'])=={'composition','isotonic','calibrated','voting'}
        for key,item in data['audits'].items():
            check(item['path'],item['sha256']);report=remember(item['path'])
            if key=='composition':
                assert report['configurations']==report['accepted']==600 and report['rejected']==0 and not report['failures']
                assert report['calibration_tolerance']==3e-6 and report['other_tolerance']==3e-8
                assert report['versions']==dict(sklearn='1.6.1',numpy='2.2.6',scipy='1.15.3')
                assert all(not r['differences'] and r['native']['prototype_unchanged'] for r in report['records'])
                assert all((old['config'],old['source'],old['source_error'])==(new['config'],new['source'],new['source_error']) for old,new in zip(baseline['records'],report['records']))
                for p,digest in report['inputs_sha256'].items():check(p,digest)
                audits[key]=dict(configurations=600,exact_predictions=True,unchanged_reference_oracle=True)
            else:
                assert all(t['passed'] for t in report['checks'])
                assert len(report['checks'])==dict(isotonic=189,calibrated=13760,voting=16965)[key]
                if key!='isotonic':assert report['fixtures']==dict(calibrated=810,voting=1200)[key]
                if key=='calibrated':assert report['executable_sha256']==data['binaries']['reference_calibrated_driver']['sha256']
                audits[key]=dict(groups=len(report['checks']),fixtures=report.get('fixtures'),recorded_prediction_ties=len(report.get('prediction_ties',[])))
        summary[profile]=dict(native_tests=16,examples=1,guards=5,audits=audits)
    remember(out/'early_cleanup_plan.json');assert len(early['files'])==34
    for item in early['files']:
        data=load(item['profile']+'.json');assert item['native_result'] in data['native']
        assert item['sha256']==data['binaries'][item['program']]['sha256'];check(item['path'],item['sha256'])
    changed={'src/'+n+'.f90' for n in modules if n!='sklearn_svm'};unchanged={}
    paths=subprocess.run(['git','ls-files','src'],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout.splitlines()
    assert len(changed)==7
    for name in paths:
        if name in changed:continue
        original=subprocess.run(['git','show','d4a2c00:'+name],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,check=True).stdout
        assert (root/name).read_bytes().replace(b'\r\n',b'\n')==original.replace(b'\r\n',b'\n'),name
        unchanged[str(root/name)]=sha(root/name)
    if a.after_cleanup:
        verified=load('verification.json');assert verified['verifier_sha256']==sha(__file__)
        for key in ['reports_sha256','unchanged_sources_sha256']:
            for p,digest in verified[key].items():check(p,digest)
        assert all(not Path(p).exists() for p in removed)
        result=dict(all_planned_executables_removed=True,files=len(removed),removed_bytes=sum(t['bytes'] for t in removed.values()),source_object_report_snapshot_hashes_verified=True,free_bytes=shutil.disk_usage(out).free,plan_sha256=sha(out/'cleanup_plan.json'),verification_sha256=sha(out/'verification.json'))
        (out/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve()];temporary=Path(os.environ['TEMP']).resolve();files=list(early['files'])
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-nusvc-composition-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    result=dict(artifact_verification_complete=True,implementation='78a389a',overall_sklearn_translation_complete=False,universal_numerical_parity=False,verifier_sha256=sha(__file__),profiles=summary,reports_sha256=reports,unchanged_sources_sha256=unchanged)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Evidence verified;',len(unchanged),'unchanged sources; cleanup',len(files),'EXEs /',sum(t['bytes'] for t in files),'bytes')


if __name__=='__main__':main()
