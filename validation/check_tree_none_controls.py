"""Audit parameter-only edits, run Source comparisons and release owned artifacts."""
from pathlib import Path
import json, os, re, stat, subprocess, sys
import build_tree_none_controls as cfg
ROOT=cfg.ROOT; OUT=cfg.OUT; sha=cfg.sha


def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_tree_none_controls','compare_tree_none_controls','compare_tree_streams','compare_adaboost_streams','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py'); frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    source='src/sklearn_search_adapters.f90'
    prior=subprocess.run(['git','show','7bfb942c:'+source],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    current=(ROOT/source).read_text(); normalized=current
    leaf="      case('max_leaf_nodes')\n        model%max_leaf_nodes=0\n        if(value%kind/=5)model%max_leaf_nodes=value%as_integer()"
    assert normalized.count(leaf)==8
    normalized=normalized.replace(leaf,"      case('max_leaf_nodes');model%max_leaf_nodes=value%as_integer()")
    features='        case(5);call model%set_max_features(1._dp)\n'
    assert normalized.count(features)==8; normalized=normalized.replace(features,'')
    depth="      case('max_depth')\n        model%max_depth=unlimited_tree_depth\n        if(value%kind/=5)model%max_depth=value%as_integer()"
    start=normalized.index('    type is(adaboost_classifier)',normalized.index('    done=.true.'))
    head,tail=normalized[:start],normalized[start:]; assert tail.count(depth)==4
    normalized=head+tail.replace(depth,"      case('max_depth');model%max_depth=value%as_integer()")
    assert normalized==prior,'production changes exceed reviewed typed parameter mappings'
    changed=subprocess.run(['git','diff','--name-only','7bfb942c','--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    assert changed==[source],changed
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    results={}
    for label,script,exe in [('none','compare_tree_none_controls','reference_tree_none_controls'),('streams','compare_tree_streams','reference_tree_streams'),('adaboost','compare_adaboost_streams','reference_adaboost_streams')]:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        results[label]=json.loads((OUT/(label+'.json')).read_bytes()); assert results[label]['status']=='passed'
        print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['none.in','none.out','streams.in','streams.out','adaboost.in','adaboost.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit_baseline='7bfb942c',adapter_sha256=sha(ROOT/source),numerical_modules_unchanged=True,
                results={label:{k:v for k,v in r.items() if k!='records'} for label,r in results.items()},inputs=frozen,
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Typed None controls validated; checked executables removed',flush=True)


if __name__=='__main__': main()
