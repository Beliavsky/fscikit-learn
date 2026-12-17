"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_oneclass_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='d327b0e5';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    name='src/sklearn_search_adapters.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('  use sklearn_kernel_svm,only:one_class_svm\n','').replace("    type is(one_class_svm);pairwise=model%kernel=='precomputed'\n",'')
    assert text==old(name)
    name='src/sklearn_outlier_bridge.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(' use sklearn_kernel_svm,only:one_class_svm\n','').replace('  type is(one_class_svm);ok=.true.\n','').replace('  type(one_class_svm)::kernel_fresh\n','')
    text=text.replace('IsolationForest, SGDOneClassSVM, OneClassSVM and composition','IsolationForest, SGDOneClassSVM and composition')
    pattern=r'^  type is\(one_class_svm\)\n.*?(?=^  class default;)'
    assert len(re.findall(pattern,text,re.M|re.S))==4
    text=re.sub(pattern,'',text,flags=re.M|re.S)
    assert text==old(name),'unreviewed preexisting outlier adapter change'
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed==set(reviewed),changed
    return dict(baseline=baseline,numerical_kernels_unchanged=True,existing_outlier_adapters_unchanged=True,source_sha256=reviewed)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_oneclass_composition','compare_oneclass_composition','compare_sgd_outlier_composition','compare_oneclass_libsvm','compare_kernel_svm_sparse','compare_svc_sparse','check_oneclass_composition_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_oneclass_composition','reference_oneclass_composition',[]),('sgd','compare_sgd_outlier_composition','reference_sgd_outlier_composition',[]),('libsvm','compare_oneclass_libsvm','reference_oneclass_libsvm_driver',[]),('guards','check_oneclass_composition_guards','test_oneclass_composition',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['composition','sgd']:assert r['status']=='passed'
        elif label=='libsvm':assert r['strict_parity']
        else:assert r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','sgd.in','sgd.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages','certificates','source_iterations']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('OneClassSVM composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
