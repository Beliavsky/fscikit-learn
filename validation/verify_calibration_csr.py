"""Audit CSR calibration evidence, retaining strict label gaps, and plan EXE cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/calibration_csr'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda name:json.loads((out/name).read_text());reports={};summary={}
    plan=load('cleanup_plan.json') if a.after_cleanup else None
    removed={t['path']:t for t in plan['files']} if plan else {}
    def check(path,digest):
        p=Path(path).resolve();key=str(p)
        if key in removed:assert not p.exists() and removed[key]['sha256']==digest,key
        else:assert sha(p)==digest,key
    def remember(path):
        p=Path(path).resolve();reports[str(p)]=sha(p);return json.loads(p.read_text())
    package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
    retained=remember(out/'retained_consumer.json');assert retained['passed'] and retained['returncode']==0
    assert retained['manifest_copy']['sha256']==package['manifest_sha256']
    assert retained['example_copy']['sha256']==package['example_copy_sha256']
    for item in [retained['manifest_copy'],retained['example_copy'],retained['exe']]:check(item['path'],item['sha256'])
    for p,digest in package['inputs_sha256'].items():check(p,digest)
    check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
    for p,digest in [(consumer/'fpm.toml',package['manifest_sha256']),(consumer/'app/main.f90',package['example_copy_sha256'])]:
        if p.exists():check(p,digest)
    for p,digest in package['binaries_sha256'].items():
        if Path(p).exists():check(p,digest)
        else:assert retained['missing_original_consumer_binaries'][p]==digest
    snapshot=remember(out/'snapshot.json');assert len(snapshot)==289
    for original,item in snapshot.items():
        if Path(original).exists():check(original,item['sha256'])
        else:assert retained['missing_original_snapshot_files'][original]==item
        check(item['copy'],item['sha256'])
    symbols=remember(out/'package_symbols.json');assert symbols['verified'] and len(symbols['required_symbols'])==5
    check(symbols['archive'],symbols['archive_sha256'])
    provenance=remember(out/'reference_provenance.json')
    assert str((root/'vendor/lbfgsb/License.txt').resolve()) in provenance['files_sha256']
    for p,digest in provenance['files_sha256'].items():check(p,digest)
    trace=remember(out/'optimizer_trace_comparison.json')
    assert trace['first_different_evaluation']==3 and trace['previous_evaluations_bitwise_identical']
    for p,digest in trace['files_sha256'].items():check(p,digest)
    constant=remember(out/'constant_sigmoid_source.json')
    assert constant['records'][0]['probability']==.3166666668113877
    assert abs(constant['records'][0]['probability']-19/60)>1e-10
    counter=remember(out/'source_stationarity_counterexample.json')
    assert any(not r['old_bound_pass'] and r['maximum']>r['old_independent_bound'] for r in counter['records'])
    for profile in ['checked','optimized']:
        data=remember(out/(profile+'.json'));assert data['status']=='complete_with_label_gaps' and len(data['native'])==16
        assert all(t['returncode']==0 for t in data['native']) and len(data['guards'])==5
        assert all(t['returncode']!=0 and 'fscikit-learn:' in t['stdout'] and not any(s in t['stderr'] for s in ['SIGFPE','SIGSEGV','Fortran runtime error']) for t in data['guards'])
        assert all(data['inputs_sha256'].get(item['copy'])==item['sha256'] for item in snapshot.values())
        for key in ['inputs_sha256','objects_sha256']:
            for p,digest in data[key].items():check(p,digest)
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        obj=next(Path(p) for p in data['objects_sha256'] if Path(p).stem=='sklearn_calibrated_classifier')
        check(obj.with_suffix('.mod'),sha(out/'deps_fresh/sklearn_calibrated_classifier.mod'))
        memory_item=data['memory'];check(memory_item['path'],memory_item['sha256']);memory=remember(memory_item['path'])
        assert memory['passed'] and memory['returncode']==0 and memory['dense_design_bytes']==4800000000
        assert 0<memory['peak_working_set_bytes']<memory['limit_bytes']==128*1024**2
        check(root/'validation/check_calibration_csr_memory.py',memory['runner_sha256'])
        assert memory['executable_sha256']==data['binaries']['test_calibration_csr']['sha256']
        assert set(data['audits'])=={'csr','composition','calibrated','boosting'};audits={}
        for name,item in data['audits'].items():
            check(item['path'],item['sha256']);report=remember(item['path'])
            if name in ['csr','composition']:
                assert report['versions']==dict(sklearn='1.6.1',numpy='2.2.6',scipy='1.15.3')
                for p,digest in report['inputs_sha256'].items():check(p,digest)
            if name=='csr':
                assert item['returncode']==1 and not report['strict_parity']
                assert report['configurations']==1200 and report['accepted']==1080 and report['rejected']==120
                assert report['failures']==[534,535,546,547,864,865] and report['rtol']==report['atol']==3e-6
                certificates={r['case']:r for r in report['label_gap_certificates']};assert set(certificates)==set(report['failures'])
                maximum=0;undefined=0
                for r in report['records']:
                    if r['source_error'] is not None:
                        assert r['native_returncode']!=0 and not r['differences'];continue
                    source=r['source'];native=r['native'];classes=np.asarray(source['classes'])
                    assert np.array_equal(native['classes'],classes) and native['prototype_unchanged'] and source['prototype_unchanged']
                    actual=np.asarray(native['proba']);expected=np.asarray(source['proba'])
                    assert np.allclose(actual,expected,rtol=3e-6,atol=3e-6,equal_nan=True)
                    # Independently require both predictions to be their own first-NaN argmax.
                    assert np.array_equal(native['prediction'],classes[np.argmax(actual,axis=1)])
                    assert np.array_equal(source['prediction'],classes[np.argmax(expected,axis=1)])
                    truth=np.resize(classes,7);weights=np.arange(1,8,dtype=float)
                    assert native['score']==np.sum(weights*(np.asarray(native['prediction'])==truth))/np.sum(weights)
                    mask=np.isfinite(actual)&np.isfinite(expected)
                    if mask.any():maximum=max(maximum,float(np.max(abs(actual[mask]-expected[mask]))))
                    undefined+=not np.isfinite(expected).all()
                    if r['case'] in certificates:
                        assert r['differences']==['prediction','score']
                        cert=certificates[r['case']];bound=8*np.finfo(float).eps;rows=np.asarray(cert['changed_rows'])
                        assert cert['bound']==bound and np.isfinite(actual).all() and np.isfinite(expected).all()
                        assert np.max(abs(actual-expected))<=bound
                        assert np.max(np.sort(actual[rows],axis=1)[:,-1]-np.sort(actual[rows],axis=1)[:,-2])<=bound
                        assert np.max(np.sort(expected[rows],axis=1)[:,-1]-np.sort(expected[rows],axis=1)[:,-2])<=bound
                    else:assert not r['differences']
                assert undefined==24
                audits[name]=dict(configurations=1200,accepted=1080,rejected=120,strict_label_score_gaps=report['failures'],undefined_response_cases=undefined,max_finite_probability_error=maximum)
            elif name=='composition':
                assert item['returncode']==0 and report['configurations']==600 and not report['failures']
                audits[name]=dict(configurations=600,strict_label_gaps=[])
            elif name=='calibrated':
                assert item['returncode']==0 and report['fixtures']==810 and len(report['checks'])==13760
                assert all(r['passed'] for r in report['checks']) and report['gradient_agreement_bound']==2.1e-9
                assert len(report['gradient_agreements'])==2200 and all(r['error']<=2.1e-9 for r in report['gradient_agreements'])
                assert len(report['ideal_stationarity_gaps'])==1170
                assert report['executable_sha256']==data['binaries']['reference_calibrated_driver']['sha256']
                audits[name]=dict(fixtures=810,groups=13760,gradient_certificates=2200,retained_ideal_stationarity_exceptions=1170,max_gradient_agreement_error=max(r['error'] for r in report['gradient_agreements']))
            else:
                assert item['returncode']==0 and report['verification_complete'] and report['fixtures']==486 and report['comparison_groups']==6966
                assert len(report['matched_rejections'])==36 and all(r['passed'] for r in report['checks'])
                assert report['gradient_agreement_bound']==3e-9 and len(report['gradient_agreements'])==657
                assert all(r['agreement_error']<=3e-9 for r in report['gradient_agreements']) and len(report['ideal_stationarity_gaps'])==307
                assert report['executable_sha256']==data['binaries']['reference_calibrated_boosting_driver']['sha256']
                check(root/'validation/compare_calibrated_boosting.py',report['validator_sha256'])
                import sklearn
                for p,digest in report['source_sha256'].items():check(Path(sklearn.__file__).parent/p,digest)
                for p,digest in report['inputs_sha256'].items():check(root/p,digest)
                audits[name]=dict(fixtures=486,groups=6966,rejections=36,gradient_certificates=657,retained_ideal_stationarity_exceptions=307,max_gradient_agreement_error=max(r['agreement_error'] for r in report['gradient_agreements']))
        summary[profile]=dict(native_tests=15,examples=1,guards=5,peak_working_set_bytes=memory['peak_working_set_bytes'],audits=audits)
    paths=subprocess.run(['git','ls-files','src'],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout.splitlines();unchanged={}
    for name in paths:
        if name=='src/sklearn_calibrated_classifier.f90':continue
        original=subprocess.run(['git','show','7b8d563:'+name],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,check=True).stdout
        assert (root/name).read_bytes().replace(b'\r\n',b'\n')==original.replace(b'\r\n',b'\n'),name
        unchanged[str(root/name)]=sha(root/name)
    assert len(unchanged)==285
    if a.after_cleanup:
        verified=load('verification.json');assert verified['verifier_sha256']==sha(__file__)
        for key in ['reports_sha256','unchanged_sources_sha256']:
            for p,digest in verified[key].items():check(p,digest)
        assert all(not Path(p).exists() for p in removed)
        result=dict(all_planned_executables_removed=True,files=len(removed),removed_bytes=sum(t['bytes'] for t in removed.values()),retained_source_object_report_snapshot_hashes_verified=True,strict_label_gaps_retained=True,previously_missing_temporary_cache_origins=len(retained['missing_original_snapshot_files']),previously_missing_original_consumer_exes=len(retained['missing_original_consumer_binaries']),free_bytes=shutil.disk_usage(out).free,plan_sha256=sha(out/'cleanup_plan.json'),verification_sha256=sha(out/'verification.json'))
        (out/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
    roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve()];temporary=Path(os.environ['TEMP']).resolve();files=[]
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-calibration-csr-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
    assert len({t['path'] for t in files})==len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
    result=dict(artifact_verification_complete=True,implementation='458540a',overall_sklearn_translation_complete=False,universal_numerical_parity=False,strict_label_gaps_retained=True,previously_missing_temporary_cache_origins=len(retained['missing_original_snapshot_files']),previously_missing_original_consumer_exes=len(retained['missing_original_consumer_binaries']),retained_archive_consumer_recheck=True,verifier_sha256=sha(__file__),profiles=summary,reports_sha256=reports,unchanged_sources_sha256=unchanged)
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('CSR calibration evidence verified; six strict label gaps retained;',len(unchanged),'unchanged sources; cleanup',len(files),'EXEs /',sum(t['bytes'] for t in files),'bytes')


if __name__=='__main__':main()
