"""Run pinned covariance adapter comparisons and remove owned build artifacts."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_covariance_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for script in ['check_covariance_composition','compare_covariance_composition','check_covariance_composition_guards','compare_robust_covariance']:
        p=ROOT/'validation'/(script+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    for label,script,exe in [('composition','compare_covariance_composition','reference_covariance_composition'),('guards','check_covariance_composition_guards','test_covariance_composition'),('robust','compare_robust_covariance','reference_robust_covariance_driver')]:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='robust':assert all(c['passed'] for c in r['checks'])
        else:assert r['status']=='passed'
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    # Check numerical covariance implementation is byte-identical to the baseline.
    kernels=['src/sklearn_covariance.f90','src/sklearn_robust_covariance.f90','src/sklearn_covariance_functions.f90','src/sklearn_shrinkage.f90']
    for name in kernels:
        old=subprocess.check_output(['git','show','740c3c1b:'+name],cwd=ROOT)
        now=(ROOT/name).read_bytes();assert now in [old,old.replace(b'\n',b'\r\n')],name
    tracked_changes=set(subprocess.check_output(['git','diff','--name-only','740c3c1b','--','src'],cwd=ROOT,text=True).splitlines())
    adapted={'src/sklearn_feature_composition.f90','src/sklearn_frozen.f90','src/sklearn_pipeline.f90','src/sklearn_search_adapters.f90'}
    assert tracked_changes in [adapted,adapted|{'src/sklearn_covariance_bridge.f90'}],tracked_changes
    prior={}
    for label in ['first','second']:
        if not (OUT/(label+'_package_report.json')).exists():continue
        old=json.loads((OUT/(label+'_package_report.json')).read_bytes())
        cleanup=json.loads((OUT/(label+'_cleanup.json')).read_bytes())
        assert old['workspace_cleanup']['removed'] and not Path(old['workspace']).exists()
        assert cleanup['executables']==len(old['binaries']) and cleanup['logical_bytes']==sum(meta['bytes'] for meta in old['binaries'].values())
        prior[label]=dict(workspace=old['workspace_cleanup'],executables=cleanup)
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','robust.in','robust.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,inputs=frozen,numerical_kernels_unchanged=kernels,
        results={label:{k:v for k,v in r.items() if k not in ['records','checks']} for label,r in results.items()},
        robust_groups=len(results['robust']['checks']),
        cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose,prior_builds=prior,total_logical_bytes=package['workspace_cleanup']['logical_bytes']+total+loose+sum(v['workspace']['logical_bytes']+v['executables']['logical_bytes'] for v in prior.values())),
        evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Covariance composition validated; checked artifacts removed',flush=True)
if __name__=='__main__':main()
