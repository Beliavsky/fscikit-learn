from pathlib import Path
import argparse,hashlib,json,os,shutil

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True);ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    out=a.directory.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda name:json.loads((out/name).read_text())
    plan=load('cleanup_plan.json') if a.after_cleanup else None
    removed={t['path']:t for t in plan['files']} if plan else {}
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
        assert len(data['native'])==26 and all(t['returncode']==0 for t in data['native'])
        for key in ['inputs_sha256','objects_sha256']:
            for path,value in data[key].items():check(path,value)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        item=data['audits']['reference'];check(item['path'],item['sha256']);reference=remember(item['path'])
        assert reference['configurations']==162 and reference['paired_rejections']==20 and not reference['failures']
        assert reference['comparison_groups']==2932
        assert reference['solver_tolerance']==dict(rtol=3e-8,atol=3e-9)
        assert reference['source_internal_failure_cases']==[115,139]
        assert reference['source_numerical_oracle_complete'] is False
        assert sum(r['source_error'] is None for r in reference['records'])==142
        assert all(r['source_error_type']=='UnboundLocalError' and 'cannot select from nonfinite fold errors' in r['stdout'] for r in reference['records'] if r['case'] in [115,139])
        assert reference['versions']==dict(sklearn='1.6.1',scipy='1.15.3',numpy='2.2.6')
        assert all('fscikit-learn:' in t['stdout'] and 'SIGFPE' not in t['stderr'] for t in reference['records'] if t['source_error'])
        differences=[v for r in reference['records'] for v in r['numeric_differences'].values()]
        assert sum(bool(r['numeric_differences']) for r in reference['records'])==116
        assert max(differences)==7.921137040632454e-13
        prior=remember(out/(profile+'_kfold_reference.json'))
        assert prior['configurations']==360 and prior['comparison_groups']==4752 and prior['paired_rejections']==63
        assert prior['failures']==[3,11,19,147,155,163] and not prior['unexpected_failures']
        assert prior['source_strict_parity'] is False
        item=data['audits']['kfold_reference'];check(item['path'],item['sha256'])
        for path,value in prior['inputs_sha256'].items():check(path,value)
        for path,value in reference['inputs_sha256'].items():check(path,value)
        memory=remember(out/(profile+'_memory.json'));assert memory['passed'] and memory['peak_working_set_bytes']<memory['limit_bytes']
        check(Path(__file__).with_name('check_coordinate_cv_paths_memory.py'),memory['runner_sha256'])
        check(data['binaries']['test_coordinate_cv_paths']['path'],memory['executable_sha256'])
        summaries[profile]=dict(native_programs=25,facade_examples=1,custom_split_cases=162,numerical_oracle_cases=142,
            paired_input_rejections=18,paired_source_internal_failures=2,kfold_cases=360,source_strict_parity=False,
            source_internal_failure_cases=[115,139],solver_nonexact_cases=sum(bool(r['numeric_differences']) for r in reference['records']),
            solver_max_scaled=max(differences),sparse_peak_bytes=memory['peak_working_set_bytes'])
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,value in package['inputs_sha256'].items():check(path,value)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'app/main.f90',package['example_copy_sha256']);check(consumer/'fpm.toml',package['manifest_sha256'])
    for path,value in package['binaries_sha256'].items():check(path,value)
    initial=remember(out/'attempt1/package.json')
    assert initial['passed'] and initial['workspace']==package['workspace']
    check(out/'attempt1/package.log',initial['log_sha256'])
    changed=[path for path,value in initial['inputs_sha256'].items() if package['inputs_sha256'].get(path)!=value]
    assert len(changed)==1 and Path(changed[0]).name=='sklearn_linear_model.f90'
    check(out/'attempt1/sklearn_linear_model.f90',initial['inputs_sha256'][changed[0]])
    failures=remember(out/'source_failure_mse.json')
    assert [record['case'] for record in failures['records']]==[115,139]
    for record in failures['records']:
        assert record['error_type']=='UnboundLocalError' and record['selected_mean_is_nan'] and record['finite_alternatives_exist']
        assert len(record['fold_mse'])==3 and len(record['mean_mse'])==5
    for path,value in failures['inputs_sha256'].items():check(path,value)
    for original,item in remember(out/'snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified'] and len(symbols['required_symbols'])==10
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
    assert retained['baseline']=='a3f00c8' and len(retained['reconstructed_modules'])==1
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
    temporary=Path(os.environ['TEMP']).resolve();files=[]
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-coordinate-cv-splits-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(dict(artifact_verification_complete=True,overall_sklearn_translation_complete=False,
        implementation='b62fd61',source_strict_parity=False,verifier_sha256=sha(Path(__file__)),profiles=summaries,reports_sha256=reports),indent=2)+'\n')
    print('Coordinate CV splits verification complete; executable cleanup:',len(files),sum(t['bytes'] for t in files),'bytes')

if __name__=='__main__':main()
