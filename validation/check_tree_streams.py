"""Checked Tree streams, fitting-body audit, retained references and cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_tree_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_tree_streams','compare_tree_streams','compare_joint_trees','compare_tree_pruning','sklearn_feature_fixtures','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    reviewed={}
    file='sklearn_tree.f90'
    prior=subprocess.run(['git','show','890ae1ff:src/'+file],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    current=(ROOT/'src'/file).read_text()
    fits=['classifier_fit','regressor_fit','classifier_fit_multi','regressor_fit_multi','extra_classifier_fit','extra_regressor_fit','extra_classifier_fit_multi','extra_regressor_fit_multi','classifier_fit_csc_multi','regressor_fit_csc_multi','classifier_fit_csc_single','classifier_fit_csr_single','classifier_fit_csr_multi','regressor_fit_csc_single','regressor_fit_csr_single','regressor_fit_csr_multi']
    prunes=['classifier_pruning_path','regressor_pruning_path','classifier_pruning_multi','regressor_pruning_multi']+[a+'_pruning_'+b+'_'+c for a in ['classifier','regressor'] for b in ['csr','csc'] for c in ['single','multi']]
    for kind,names in [('subroutine',fits+['prune_fitted_tree']),('function',prunes)]:
        for name in names:
            pattern=r'^  '+kind+' '+name+r'\(.*?^  end '+kind
            old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0]
            if name=='prune_fitted_tree':
                change='\n        ! Source _add_node leaves retain zero-initialized missing-direction metadata.\n        self%nodes_(node)%missing_go_left=.false.'
                assert new.count(change)==1 and new.replace(change,'')==old,'only pruned-leaf missing metadata may change'
            reviewed[name]=hashlib.sha256(new.encode()).hexdigest();current=current.replace(new,old)
    assert current==prior,'splitting kernel, legacy RNG hooks and code outside reviewed wrappers/pruning metadata must remain unchanged'
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    jobs=[('streams','compare_tree_streams','reference_tree_streams',[]),
          ('joint','compare_joint_trees','reference_joint_tree_driver',[]),
          ('pruning','compare_tree_pruning','reference_tree_pruning_driver',['--profile','checked'])]
    results={}
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert process.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-5000:])
        result=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='streams':assert result['status']=='passed'
        elif label=='joint':assert result['failed_configurations']==0 and result['native_returncode']==0
        else:assert result['checks'] and all(c['passed'] for c in result['rejections'])
        results[label]=result;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for path,meta in package['binaries'].items():
        p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['streams.in','streams.out','joint.in','joint.stdout','joint.stderr']:
        p=OUT/name;assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit_baseline='890ae1ff',reviewed_fit_sha256=reviewed,
                direct={k:v for k,v in results['streams'].items() if k!='records'},
                retained_joint={k:v for k,v in results['joint'].items() if k!='records'},
                retained_pruning={k:v for k,v in results['pruning'].items() if k not in ['checks','inventories']},retained_pruning_groups=len(results['pruning']['checks']),
                inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Tree streams validated; staged executables removed',flush=True)


if __name__=='__main__':main()
