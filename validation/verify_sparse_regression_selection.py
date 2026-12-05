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
        assert len(data['native'])==14 and all(t['returncode']==0 for t in data['native'])
        for key in ['inputs_sha256','objects_sha256']:
            for path,value in data[key].items():check(path,value)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        item=data['audits']['reference'];check(item['path'],item['sha256']);reference=remember(item['path'])
        assert reference['configurations']==418 and reference['paired_rejections']==26 and not reference['failures']
        assert reference['comparison_groups']==6664
        assert reference['probability_tail_tolerance']==dict(rtol=3e-10,atol=1e-300,inherited=True)
        probability_differences=[r['probability_difference']['max_relative'] for r in reference['records'] if r['probability_difference']]
        assert len(probability_differences)==248 and max(probability_differences)<1.5e-12
        assert reference['versions']==dict(sklearn='1.6.1',scipy='1.15.3',numpy='2.2.6')
        assert all('fscikit-learn:' in t['stdout'] and 'SIGFPE' not in t['stderr'] for t in reference['records'] if t['source_error'])
        for path,value in reference['inputs_sha256'].items():check(path,value)
        memory=remember(out/(profile+'_memory.json'));assert memory['passed'] and memory['peak_working_set_bytes']<memory['limit_bytes']
        check(Path(__file__).with_name('check_sparse_regression_selection_memory.py'),memory['runner_sha256'])
        check(data['binaries']['test_sparse_regression_selection']['path'],memory['executable_sha256'])
        summaries[profile]=dict(native_programs=13,facade_examples=1,source_cases=418,paired_rejections=26,
            sparse_peak_bytes=memory['peak_working_set_bytes'],nonexact_probability_cases=len(probability_differences),max_probability_relative_error=max(probability_differences))
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,value in package['inputs_sha256'].items():check(path,value)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'app/main.f90',package['example_copy_sha256']);check(consumer/'fpm.toml',package['manifest_sha256'])
    for path,value in package['binaries_sha256'].items():check(path,value)
    for original,item in remember(out/'snapshot.json').items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified']
    check(symbols['archive'],symbols['archive_sha256'])
    coherence=remember(out/'interface_coherence.json');assert coherence['coherent_package_rebuild']
    assert set(coherence['modules'])=={'sklearn_mutual_info','sklearn_univariate_selection'}
    for name,item in coherence['modules'].items():
        digest=item['package_module_sha256'];check(out/'deps_fresh'/(name+'.mod'),digest)
        assert all(value==digest for value in item['profile_modules_sha256'].values())
        for profile in ['checked','optimized']:
            data=load(profile+'.json');obj=next(Path(path) for path in data['objects_sha256'] if Path(path).name==name+'.o')
            check(obj.with_suffix('.mod'),digest)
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
    roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve()]
    temporary=Path(os.environ['TEMP']).resolve();files=[]
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-sparse-regression-selection-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(dict(artifact_verification_complete=True,overall_sklearn_translation_complete=False,
        implementation='05a1ead',verifier_sha256=sha(Path(__file__)),profiles=summaries,reports_sha256=reports),indent=2)+'\n')
    print('Sparse regression selectors verification complete; executable cleanup:',len(files),sum(t['bytes'] for t in files),'bytes')

if __name__=='__main__':main()
