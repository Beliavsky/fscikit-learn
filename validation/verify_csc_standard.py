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
        assert len(data['native'])==17 and all(t['returncode']==0 for t in data['native'])
        for key in ['inputs_sha256','objects_sha256']:
            for path,value in data[key].items():check(path,value)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        item=data['audits']['reference'];check(item['path'],item['sha256']);reference=remember(item['path'])
        assert reference['configurations']==170 and reference['paired_rejections']==15 and not reference['failures']
        assert reference['versions']==dict(sklearn='1.6.1',scipy='1.15.3',numpy='2.2.6')
        assert reference['exact_configurations']==165 and reference['comparison_groups']==3720
        assert reference['strict_difference_cases']==[145,147,149,151,153]
        for row in reference['records']:
            if row['strict_differences']:
                assert row['case'] in reference['strict_difference_cases'] and row['dense_state_replay_differences']==[]
                assert max(row['max_ulp_errors'].values(),default=0)<=2
        summaries[profile+'_dense_limit']=dict(strict_difference_cases=reference['strict_difference_cases'],maximum_ulp=2,source_state_replay_exact=True)
        assert all('fscikit-learn:' in t['stdout'] and 'SIGFPE' not in t['stderr'] for t in reference['records'] if t['source_error'])
        for path,value in reference['inputs_sha256'].items():check(path,value)
        memory=remember(out/(profile+'_memory.json'));assert memory['passed'] and memory['peak_working_set_bytes']<memory['limit_bytes']
        check(Path(__file__).with_name('check_csc_standard_memory.py'),memory['runner_sha256'])
        check(data['binaries']['test_csc_standard']['path'],memory['executable_sha256'])
        summaries[profile]=dict(native_programs=16,facade_examples=1,source_cases=170,paired_rejections=15,
            sparse_peak_bytes=memory['peak_working_set_bytes'])
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,value in package['inputs_sha256'].items():check(path,value)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'app/main.f90',package['example_copy_sha256']);check(consumer/'fpm.toml',package['manifest_sha256'])
    for path,value in package['binaries_sha256'].items():check(path,value)
    # The initial package predates the IEEE guard refinement. It proves the
    # compiled binding layout used by profile dependencies, not final bodies.
    # The final fresh package above independently verifies current sources.
    initial=remember(out/'initial_package.json');assert initial['passed']
    check(out/'initial_package.log',initial['log_sha256'])
    initial_work=Path(initial['workspace'])
    check(initial_work/'fpm.toml',initial['manifest_sha256']);check(initial_work/'app/main.f90',initial['example_copy_sha256'])
    for path,value in initial['binaries_sha256'].items():check(path,value)
    for original,item in remember(out/'initial_snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    for original,item in remember(out/'interface_snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    interface=remember(out/'interface_coherence.json');assert interface['compiled_against_new_bindings']
    digest=interface['interface_module_sha256'];assert interface['checked_module_sha256']==digest and interface['optimized_module_sha256']==digest
    check(Path(interface['interface_baseline'])/'sklearn_standard_scaling.mod',digest)
    check(Path(interface['interface_baseline'])/'dependency.a',interface['baseline_archive_sha256'])
    for profile in ['checked','optimized']:
        data=load(profile+'.json');obj=next(Path(path) for path in data['objects_sha256'] if Path(path).name=='sklearn_standard_scaling.o')
        check(obj.with_suffix('.mod'),digest)
    check(out/'deps_final/sklearn_standard_scaling.mod',digest)
    control=remember(out/'old_dense_control.json');assert control['all_outputs_byte_equal'] and len(control['records'])==5
    assert all(row['byte_equal'] and row['old_output_sha256']==row['current_output_sha256'] for row in control['records'])
    check(control['executable'],control['executable_sha256'])
    for path,value in control['inputs_sha256'].items():check(path,value)
    for path,value in control['output_files_sha256'].items():check(path,value)
    for original,item in remember(out/'snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified']
    check(symbols['archive'],symbols['archive_sha256'])
    retained=remember(out/'retained_sources.json');assert all(t['reconstructed_equals_baseline'] for t in retained['reconstructed_modules'].values())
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
    roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve(),initial_work.resolve()]
    temporary=Path(os.environ['TEMP']).resolve();files=[]
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-csc-standard-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(dict(artifact_verification_complete=True,overall_sklearn_translation_complete=False,
        implementation='ef4d11a',verifier_sha256=sha(Path(__file__)),profiles=summaries,reports_sha256=reports),indent=2)+'\n')
    print('CSC StandardScaler verification complete; executable cleanup:',len(files),sum(t['bytes'] for t in files),'bytes')

if __name__=='__main__':main()
