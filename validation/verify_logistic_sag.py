from pathlib import Path
import argparse,hashlib,json,os,shutil


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--after-cleanup',action='store_true')
    a=ap.parse_args();out=a.directory.resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    read=lambda n:json.loads((out/n).read_text())
    plan=read('cleanup_plan.json') if a.after_cleanup else None
    removed={t['path']:t for t in plan['files']} if plan else {}
    reports={};binaries={};summaries={}
    external={}
    for profile in ['checked','optimized']:
        external.update(read(profile+'_external_missing.json'))
    def check(path,expected):
        p=Path(path).resolve();key=str(p)
        if key in removed:
            assert removed[key]['sha256']==expected and not p.exists(),key
        elif key in external and not p.exists():
            assert external[key]==expected,key
        else:assert sha(p)==expected,key
    def remember(path):
        p=Path(path).resolve();reports[str(p)]=sha(p)
        return json.loads(p.read_text())
    counts=dict(kernel=360,l2_estimators=324,l1_estimators=324,dual_estimators=324,
        l2_cv=288,l1_cv=288,dual_cv=288,retained_lbfgs=156,retained_cg=228,
        retained_wolfe=8,retained_warm=111,sag_kernel=468,sag_l2_base=381,
        saga_l2_base=381,saga_l1_base=381,saga_elasticnet_base=381,
        sag_none_base=381,saga_none_base=381,sag_l2_cv=192,saga_l2_cv=192,
        saga_l1_cv=192,saga_elastic_cv=96)
    expected={key:[] for key in counts}
    expected.update(l1_cv=[269],retained_lbfgs=[147])
    for profile in ['checked','optimized']:
        data=remember(out/(profile+'.json'))
        assert len(data['native'])==50 and all(t['returncode']==0 for t in data['native'])
        for kind in ['inputs_sha256','objects_sha256']:
            for path,value in data[kind].items():check(path,value)
        for item in data['binaries'].values():
            check(item['path'],item['sha256']);binaries[item['path']]=item['sha256']
        assert set(data['audits'])==set(counts)|{'wide_memory'}
        for key,item in data['audits'].items():
            check(item['path'],item['sha256']);nested=remember(item['path'])
            if key=='wide_memory':
                assert nested['passed'] and nested['peak_working_set_bytes']<nested['dense_design_bytes']
            else:
                assert nested['configurations']==counts[key],(profile,key,nested['configurations'])
                assert nested['failures']==expected[key],(profile,key,nested['failures'])
            for path,value in nested.get('inputs_sha256',{}).items():check(path,value)
        summaries[profile]=dict(native_programs=50,source_configurations=sum(counts.values()),
            sag_saga_configurations=sum(v for k,v in counts.items() if k.startswith('sag')),
            retained_strict_differences={k:v for k,v in expected.items() if v})
    for profile in ['checked','optimized']:
        for solver in ['sag','saga']:
            data=remember(out/(profile+'_'+solver+'_warm.json'))
            assert data['configurations']==111 and data['successful_fits']==331 and data['paired_rejections']==11
            assert not data['failures'] and data['random_state']==0
            for path,value in data['inputs_sha256'].items():check(path,value)
    extra=remember(out/'extra_native.json')
    for path,value in extra['inputs_sha256'].items():check(path,value)
    for profile,item in extra['checks'].items():
        assert item['state_passed'] and item['wide_memory_passed'] and 0<item['peak_bytes']<204800000
        summaries[profile]['sag_warm_scenarios']=222
        summaries[profile]['sag_sparse_peak_bytes']=item['peak_bytes']
    for profile in ['checked','optimized']:
        diagnostic=remember(out/(profile+'_l1_cv_diagnostics.json'))
        assert diagnostic['diagnostics_verified'] and diagnostic['strict_failures_retained']==[269]
        check(diagnostic['report'],diagnostic['report_sha256'])
        assert len(diagnostic['records'])==1 and diagnostic['records'][0]['selected_C_identical']
    for profile,item in remember(out/'extra_clone.json').items():
        assert item['passed'] and item['returncode']==0
        for path,value in item['inputs_sha256'].items():check(path,value)
    for path,item in remember(out/'published_extra_sources.json').items():
        check(path,item['sha256']);check(item['original'],item['sha256'])
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,value in package['inputs_sha256'].items():check(path,value)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    check(consumer/'app/main.f90',package['example_copy_sha256'])
    check(consumer/'fpm.toml',package['manifest_sha256'])
    for path,value in package['binaries_sha256'].items():check(path,value);binaries[path]=value
    snapshot=remember(out/'snapshot.json')
    for original,item in snapshot.items():check(original,item['sha256']);check(item['copy'],item['sha256'])
    assert all(remember(out/'snapshot_symbols.json').values())
    tool=remember(out/'restored_fpm.json');assert tool['identical_to_previous_tool']
    check(tool['path'],tool['sha256'])
    if a.after_cleanup:
        old=read('verification.json')
        assert sha(Path(__file__))==old['verifier_sha256']
        for path,value in old['reports_sha256'].items():check(path,value)
        assert all(not Path(p).exists() for p in removed)
        result=dict(all_planned_executables_removed=True,files=len(removed),
            removed_bytes=sum(t['bytes'] for t in removed.values()),externally_missing_executables=len(external),free_bytes=shutil.disk_usage(out).free,
            source_object_report_snapshot_hashes_verified=True,
            verification_sha256=sha(out/'verification.json'),plan_sha256=sha(out/'cleanup_plan.json'))
        (out/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    roots=[Path((out/name).read_text().strip()).resolve() for name in
        ['workspace.txt','checked_workspace.txt','optimized_workspace.txt','checked_recovered_workspace.txt','optimized_recovered_workspace.txt']]+[consumer.resolve()]
    temporary=Path(os.environ['TEMP']).resolve();files=[]
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-logistic-sag-')
        assert not work.is_symlink()
        for p in work.rglob('*.exe'):
            absolute=p.resolve();assert absolute.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(absolute),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    (out/'verification.json').write_text(json.dumps(dict(retained_artifact_verification_complete=True,historical_artifact_verification_complete=False,
        overall_sklearn_translation_complete=False,strict_universal_parity=False,
        implementation='7f2f70d',verifier_sha256=sha(Path(__file__)),historical_executable_bytes_verified=False,externally_missing_executables=external,profiles=summaries,reports_sha256=reports,binaries_sha256=binaries),indent=2)+'\n')
    print('Verified profiles; planned executable cleanup:',len(files),sum(t['bytes'] for t in files),'bytes')

if __name__=='__main__':main()
