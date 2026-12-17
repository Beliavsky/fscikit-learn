"""Unbounded defaults, iterative builder audit, retained references and cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_unlimited_depth as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def old_file(name):
    return subprocess.run(['git','show','597c6230:'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')


def main():
    package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_unlimited_depth','compare_unlimited_depth','check_unlimited_depth_memory','compare_tree_streams','compare_joint_trees','compare_tree_pruning','compare_adaboost_streams','sklearn_tree_runtime','sklearn_feature_fixtures']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    prior=old_file('src/sklearn_tree.f90');current=(ROOT/'src/sklearn_tree.f90').read_text();reviewed={}
    grow_pattern=r'^    recursive integer function grow\(.*?^    end function'
    old_grow=re.search(grow_pattern,prior,re.M|re.S)[0];new_grow=re.search(grow_pattern,current,re.M|re.S)[0]
    assert new_grow.replace('record%middle_value=middle;record%known=nconstant','record%middle_value=middle')==old_grow,'splitter mathematics must remain unchanged'
    reviewed['grow']=hashlib.sha256(new_grow.encode()).hexdigest()
    pattern=r'^    subroutine grow_depth_first\(\).*?^    end subroutine'
    added=re.search(pattern,current,re.M|re.S)[0];reviewed['grow_depth_first']=hashlib.sha256(added.encode()).hexdigest();current=current.replace(added+'\n','')
    pattern=r'^  subroutine prune_fitted_tree\(.*?^  end subroutine'
    old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0];reviewed['prune_fitted_tree']=hashlib.sha256(new.encode()).hexdigest();current=current.replace(new,old)
    current=current.replace(new_grow,old_grow).replace('integer :: node=0,first=0,last=0,pos=0,depth=0,known=0','integer :: node=0,first=0,last=0,pos=0,depth=0')
    current=current.replace('      frontier_samples=active;call grow_depth_first()','      root=grow(active,0,0,0._dp)')
    current=current.replace('  ! sklearn tree/_classes.py maps max_depth=None to np.iinfo(np.int32).max.\n  integer,parameter,public::unlimited_tree_depth=huge(0)\n','').replace('max_depth=unlimited_tree_depth,','max_depth=100,')
    assert current==prior,'tree code outside the reviewed defaults/traversal must remain unchanged'
    for file in ['src/sklearn_forest_core.f90','src/sklearn_search_adapters.f90','app/reference_bagging_driver.f90']:
        text=(ROOT/file).read_text()
        if file.endswith('sklearn_forest_core.f90'):text=text.replace('n_estimators=100,max_depth=unlimited_tree_depth,','n_estimators=100,max_depth=100,')
        elif file.endswith('sklearn_search_adapters.f90'):
            text=text.replace('use sklearn_tree, only: decision_tree_classifier,decision_tree_regressor,unlimited_tree_depth','use sklearn_tree, only: decision_tree_classifier,decision_tree_regressor')
            text=text.replace("      case('max_depth')\n        model%max_depth=unlimited_tree_depth\n        if(value%kind/=5)model%max_depth=value%as_integer()","      case('max_depth');model%max_depth=value%as_integer()")
        else:text=text.replace('%max_depth=unlimited_tree_depth;','%max_depth=100;')
        assert text==old_file(file),('unexpected change',file)
    bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    jobs=[('depth','compare_unlimited_depth','reference_unlimited_depth',[]),('memory','check_unlimited_depth_memory','reference_unlimited_depth',[]),
          ('streams','compare_tree_streams','reference_tree_streams',[]),('joint','compare_joint_trees','reference_joint_tree_driver',[]),
          ('pruning','compare_tree_pruning','reference_tree_pruning_driver',['--profile','checked']),('adaboost','compare_adaboost_streams','reference_adaboost_streams',[])]
    results={}
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['depth','streams','adaboost']:assert r['status']=='passed'
        elif label=='memory':assert r['passed']
        elif label=='joint':assert r['failed_configurations']==0 and r['native_returncode']==0
        else:assert r['checks'] and all(c['passed'] for c in r['rejections'])
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['depth.in','depth.out','streams.in','streams.out','joint.in','joint.stdout','joint.stderr','adaboost.in','adaboost.out']:
        p=OUT/name;assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit_baseline='597c6230',reviewed_sha256=reviewed,splitter_math_unchanged=True,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','inventories']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},inputs=frozen,
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Unbounded depth validated; checked executables removed',flush=True)


if __name__=='__main__':main()
