"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_sgd_outlier_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    baseline='ad56b5b8';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    names=['sklearn_mixture_protocol','sklearn_feature_composition','sklearn_pipeline','sklearn_search_adapters','sklearn_search','sklearn_metric_scorers']
    renames=[('sklearn_outlier_bridge','sklearn_isolation_bridge'),('outlier_leaf','isolation_leaf'),('fit_outlier_storage','fit_isolation_storage'),('outlier_response','isolation_response'),('reset_outlier','reset_isolation'),('set_outlier_parameter','set_isolation_parameter'),('outlier pipeline has no default score','IsolationForest pipeline has no default score'),('outlier estimator has no default score','IsolationForest has no default score')]
    for stem in names:
        name='src/'+stem+'.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
        for a,b in renames:text=text.replace(a,b)
        assert text==old(name),('unreviewed adapter change',name)
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    allowed={'src/'+stem+'.f90' for stem in names}|{'src/sklearn_isolation_bridge.f90','src/sklearn_outlier_bridge.f90'}
    assert changed<=allowed,changed-allowed
    assert (ROOT/'src/sklearn_sgd_one_class.f90').read_text()==old('src/sklearn_sgd_one_class.f90')
    for name in ['src/sklearn_isolation_bridge.f90','src/sklearn_outlier_bridge.f90']:reviewed[name]=sha(ROOT/name)
    return dict(baseline=baseline,numerical_kernels_unchanged=True,adapter_changes_are_names_only=True,source_sha256=reviewed)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_sgd_outlier_composition','compare_sgd_outlier_composition','compare_isolation_composition','compare_sgd_one_class_controls','compare_linear_svm','compare_linear_svr_dual','check_sgd_outlier_composition_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_sgd_outlier_composition','reference_sgd_outlier_composition',[]),('isolation','compare_isolation_composition','reference_isolation_composition',[]),('controls','compare_sgd_one_class_controls','reference_sgd_one_class_controls_driver',[]),('guards','check_sgd_outlier_composition_guards','test_sgd_outlier_composition',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['composition','isolation']:assert r['status']=='passed'
        elif label=='controls':assert r['strict_parity']
        else:assert r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','isolation.in','isolation.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('SGDOneClassSVM composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
