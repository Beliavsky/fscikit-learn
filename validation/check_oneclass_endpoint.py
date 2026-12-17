"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_oneclass_endpoint as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    baseline='d0ce3558';name='src/sklearn_kernel_svm.f90';text=(ROOT/name).read_text()
    new="call require(self%nu>0.and.self%nu<=1,'OneClassSVM requires 0 < nu <= 1')"
    old="call require(self%nu>0.and.self%nu<1,'OneClassSVM requires 0 < nu < 1')"
    assert text.count(new)==2
    previous=subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    assert text.replace(new,old)==previous
    changed=subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    assert changed==[name],changed
    return dict(baseline=baseline,only_change='two inclusive nu parameter checks',solver_unchanged=True,source_sha256={name:sha(ROOT/name)})


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_oneclass_endpoint','compare_oneclass_endpoint','compare_oneclass_composition','compare_oneclass_libsvm','compare_kernel_svm_sparse','compare_svc_sparse','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('endpoint','compare_oneclass_endpoint','reference_oneclass_libsvm_driver',[]),('composition','compare_oneclass_composition','reference_oneclass_composition',[]),('libsvm','compare_oneclass_libsvm','reference_oneclass_libsvm_driver',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['endpoint','composition']:assert r['status']=='passed'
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
    for name in ['composition.in','composition.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages','certificates','source_iterations']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('OneClassSVM inclusive endpoint validated; checked executables removed',flush=True)


if __name__=='__main__':main()
