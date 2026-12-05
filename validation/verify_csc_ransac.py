from pathlib import Path
import argparse,hashlib,json,os,shutil

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True);ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    out=a.directory.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda name:json.loads((out/name).read_text())
    plan=load('cleanup_plan.json') if a.after_cleanup else None
    early=load('early_cleanup_plan.json')
    removed={t['path']:t for t in (plan['files'] if plan else early['files'])}
    def check(path,value):
        p=Path(path).resolve();key=str(p)
        if key in removed:assert not p.exists() and removed[key]['sha256']==value,key
        else:assert sha(p)==value,key
    reports={};summaries={}
    def remember(path):
        p=Path(path).resolve();reports[str(p)]=sha(p);return json.loads(p.read_text())
    for profile in ['checked','optimized']:
        data=remember(out/(profile+'.json'));assert data['status']=='complete'
        snapshot=load('snapshot.json');assert len(snapshot)==288
        assert all(data['inputs_sha256'].get(item['copy'])==item['sha256'] for item in snapshot.values())
        assert len(data['native'])==33 and all(t['returncode']==0 for t in data['native'])
        for key in ['inputs_sha256','objects_sha256']:
            for path,value in data[key].items():check(path,value)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        item=data['audits']['reference'];check(item['path'],item['sha256']);reference=remember(item['path'])
        assert reference['configurations']==306 and reference['paired_rejections']==14 and not reference['failures']
        assert reference['comparison_groups']==5256
        assert reference['solver_tolerance']==dict(rtol=3e-8,atol=3e-8)
        assert sum(r['source_error'] is None for r in reference['records'])==292
        assert reference['versions']==dict(sklearn='1.6.1',scipy='1.15.3',numpy='2.2.6')
        assert all('fscikit-learn:' in t['stdout'] and not any(v in t['stderr'] for v in ['SIGFPE','SIGSEGV','Fortran runtime error']) for t in reference['records'] if t['source_error'])
        assert all(not r['numeric_differences'] for r in reference['records'])
        prior=remember(out/(profile+'_prior_reference.json'));baseline=remember(out/'baseline_reference.json')
        assert prior['sklearn']=='1.6.1' and prior['configurations']==714 and prior['successful_fits']==599 and prior['source_rejections']==115
        failures=[i for i,record in enumerate(prior['records']) if record['differences']]
        expected=[i for i,record in enumerate(baseline['records']) if record['differences']]
        assert failures==expected==[3,9,15,39,45,51,81,87,219,225,231,255,261,267,291,297,303]
        assert prior['native_fit_failures']==baseline['native_fit_failures']==1
        assert prior['input_sha256']==baseline['input_sha256']
        item=data['audits']['prior_reference'];check(item['path'],item['sha256']);assert item['returncode']!=0 and item['failures']==failures
        for path,value in prior['sha256'].items():check(path,value)
        for path,value in baseline['sha256'].items():check(path,value)
        for path,value in reference['inputs_sha256'].items():check(path,value)
        memory=remember(out/(profile+'_memory.json'));assert memory['passed'] and memory['peak_working_set_bytes']<memory['limit_bytes']
        check(Path(__file__).with_name('check_csc_ransac_memory.py'),memory['runner_sha256'])
        check(data['binaries']['test_csc_ransac']['path'],memory['executable_sha256'])
        summaries[profile]=dict(native_programs=32,facade_examples=1,csc_cases=306,numerical_oracle_cases=292,paired_input_rejections=14,
            prior_configurations=714,prior_strict_failure_cases=failures,source_strict_parity=False,solver_nonexact_cases=0,solver_max_scaled=0,
            sparse_peak_bytes=memory['peak_working_set_bytes'])
    early=remember(out/'early_cleanup_plan.json')
    for entry in early['files']:
        data=load(entry['profile']+'.json');assert data['binaries'][entry['program']]['sha256']==entry['sha256']
        assert entry['native_result'] in data['native'] and entry['native_result']['returncode']==0
        check(entry['path'],entry['sha256'])
    build=remember(out/'baseline_build.json');assert build['baseline']=='1586693'
    check(out/'baseline_sklearn_linear_model.f90',build['source_sha256']);check(build['archive'],build['archive_sha256'])
    check(build['executable'],build['executable_sha256']);check(build['package_report'],build['package_report_sha256'])
    previous_package=json.loads(Path(build['package_report']).read_text())
    source_key=next(k for k in previous_package['inputs_sha256'] if Path(k).name=='sklearn_linear_model.f90')
    assert previous_package['inputs_sha256'][source_key]==build['source_sha256']
    previous_symbols=remember(out.parent/'csc_huber/package_symbols.json');assert previous_symbols['archive_sha256']==build['archive_sha256']
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,value in package['inputs_sha256'].items():check(path,value)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'app/main.f90',package['example_copy_sha256']);check(consumer/'fpm.toml',package['manifest_sha256'])
    for path,value in package['binaries_sha256'].items():check(path,value)
    for original,item in remember(out/'snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified'] and len(symbols['required_symbols'])==9
    check(symbols['archive'],symbols['archive_sha256'])
    coherence=remember(out/'interface_coherence.json');assert coherence['coherent_package_rebuild']
    assert set(coherence['modules'])=={'sklearn_linear_model','sklearn_model_selection_features'}
    for name,item in coherence['modules'].items():
        digest=item['package_module_sha256'];check(out/'deps_fresh'/(name+'.mod'),digest)
        assert set(item['profile_modules_sha256'])=={'checked','optimized'}
        assert all(value==digest for value in item['profile_modules_sha256'].values())
        for profile in ['checked','optimized']:
            data=load(profile+'.json');obj=next(Path(path) for path in data['objects_sha256'] if Path(path).name==name+'.o')
            check(obj.with_suffix('.mod'),digest)
    retained=remember(out/'retained_sources.json');assert all(t['reconstructed_equals_baseline'] for t in retained['reconstructed_modules'].values())
    assert retained['baseline']=='1586693' and len(retained['reconstructed_modules'])==1
    assert len(retained['unchanged_sources_sha256'])==284
    for path,item in retained['reconstructed_modules'].items():check(path,item['sha256'])
    for path,value in retained['unchanged_sources_sha256'].items():check(path,value)
    if a.after_cleanup:
        original=load('verification.json');assert original['verifier_sha256']==sha(Path(__file__))
        for path,value in original['reports_sha256'].items():check(path,value)
        assert all(not Path(p).exists() for p in removed)
        result=dict(all_planned_executables_removed=True,files=len(removed),removed_bytes=sum(t['bytes'] for t in removed.values()),
            source_object_report_snapshot_hashes_verified=True,free_bytes=shutil.disk_usage(out).free,
            plan_sha256=sha(out/'cleanup_plan.json'),verification_sha256=sha(out/'verification.json'))
        (out/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve()]
    temporary=Path(os.environ['TEMP']).resolve();files=list(early['files'])
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-csc-ransac-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(dict(artifact_verification_complete=True,overall_sklearn_translation_complete=False,
        implementation='cb878a9',source_strict_parity=False,verifier_sha256=sha(Path(__file__)),profiles=summaries,reports_sha256=reports),indent=2)+'\n')
    print('CSC RANSAC verification complete; executable cleanup:',len(files),sum(t['bytes'] for t in files),'bytes')

if __name__=='__main__':main()
