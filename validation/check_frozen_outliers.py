"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys, argparse
import build_frozen_outliers as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='f4951346';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    def function(text,name):
        a=text.rfind('\n',0,text.index('function '+name+'('))+1
        b=text.index('  end function',a)+len('  end function\n')
        return text[a:b]
    name='src/sklearn_outlier_bridge.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(' public::outlier_fitted,outlier_features\n','')
    for method in ['outlier_fitted','outlier_features']:
        a=text.rfind('\n',0,text.index('function '+method+'('))+1;b=text.index(' end function\n',a)+len(' end function\n');text=text[:a]+text[b:]
    assert text==old(name)
    name='src/sklearn_frozen.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=re.sub(r'^  use sklearn_outlier_bridge,only:.*\n    outlier_response,.*\n','',text,flags=re.M)
    pattern=r'^    if\(outlier_leaf\(self%estimator\)\)then\n.*?^    end if\n'
    assert len(re.findall(pattern,text,re.M|re.S))==9;text=re.sub(pattern,'',text,flags=re.M|re.S)
    pattern=r'^    if\(associated\(self%estimator\)\)then\n      if\(outlier_score_supported.*?^    end if\n'
    assert len(re.findall(pattern,text,re.M|re.S))==2;text=re.sub(pattern,'',text,flags=re.M|re.S)
    pattern=r'^    if\(outlier_leaf\(model\)\)then\n.*?^    end if\n'
    assert len(re.findall(pattern,text,re.M|re.S))==2;text=re.sub(pattern,'',text,flags=re.M|re.S)
    for method in ['frozen_labels','frozen_decision']:
        block=function(text,method);replacement=re.sub(r'^    type\(composition_matrix\)::input\n','',block,flags=re.M);text=text.replace(block,replacement,1)
    block=function(text,'frozen_component_decision');text=text.replace(block,block.replace('values(:,:),vector(:)','values(:,:)'),1)
    assert text==old(name),'unreviewed existing frozen response/score change'
    name='src/sklearn_pipeline.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    for method in ['pipeline_is_fitted','pipeline_features']:
        text=text.replace(function(text,method),function(old(name),method),1)
    text=text.replace("call require(self%is_fitted(),'Pipeline is not fitted')","call require(self%fitted_,'Pipeline is not fitted')")
    block=function(text,'pipeline_metadata')
    text=text.replace(block,block.replace("call require(self%fitted_,'Pipeline is not fitted')","call require(self%is_fitted(),'Pipeline is not fitted')"),1)
    assert text==old(name),'unreviewed pipeline change'
    name='src/sklearn_pairwise_protocol.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('only:svc,nu_svc,svr,nu_svr,one_class_svm','only:svc,nu_svc,svr,nu_svr').replace('only:local_outlier_factor,kneighbors_classifier','only:kneighbors_classifier')
    text=text.replace("  type is(one_class_svm);value=model%kernel=='precomputed'\n",'').replace("  type is(local_outlier_factor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)\n",'')
    assert text==old(name)
    name='src/sklearn_search_adapters.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('    type is(frozen_estimator);pairwise=model%bridge_pairwise()\n','')
    assert text==old(name)
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed==set(reviewed),changed
    return dict(baseline=baseline,numerical_kernels_unchanged=True,previous_frozen_dispatch_unchanged=True,source_sha256=reviewed)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_frozen_outliers','compare_frozen_outliers','compare_frozen_supervised_scores','compare_lof_composition','check_frozen_outlier_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_frozen_outliers','reference_frozen_outliers',[]),('lof','compare_lof_composition','reference_lof_composition',[]),('guards','check_frozen_outlier_guards','test_frozen_outliers',['--reference-executable',str(bins['reference_frozen_outliers'])])]
    for label,script,exe,extra in jobs:
        cached=OUT/(label+'.json')
        if args.resume and label in ['composition','lof'] and cached.exists():
            r=json.loads(cached.read_bytes())
            assert r['status']=='passed' and r['native_sha256']==sha(bins[exe]) and r['validator_sha256']==sha(ROOT/'validation'/(script+'.py'))
            assert all(sha(p)==h for p,h in r['source_sha256'].items())
            results[label]=r;print(label,'verified cached PASS',flush=True);continue
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        assert r.get('status')=='passed' if label!='guards' else r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    folder=OUT/'supervised';assert not folder.exists()
    with (OUT/'supervised.log').open('w') as log:
        run=subprocess.run([sys.executable,str(ROOT/'validation/compare_frozen_supervised_scores.py'),'--driver',str(bins['reference_frozen_supervised_scores_driver']),'--output-dir',str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert run.returncode==0,(OUT/'supervised.log').read_text(errors='replace')[-4500:]
    results['supervised']=json.loads((folder/'report.json').read_bytes());assert results['supervised']['status']=='passed';print('supervised PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','lof.in','lof.out','guards.precomputed_cv.in','guards.precomputed_cv.out','guards.training_scorer.in','guards.training_scorer.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    supervised_loose=0
    for p in folder.rglob('*.txt'):
        assert p.name in ['input.txt','native.txt'] and p.resolve().is_relative_to(folder.resolve())
        for part in [p,*p.parents]:
            if part==OUT.parent:break
            assert not part.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        supervised_loose+=p.stat().st_size;p.unlink()
    loose+=supervised_loose
    previous_cleanup=None
    previous=OUT/'first_checked_build'
    if previous.exists():
        previous_cleanup=json.loads((previous/'cleanup.json').read_bytes());previous_loose=0
        candidates=list((previous/'supervised').rglob('*.txt'))+[p for p in previous.iterdir() if p.suffix in ['.in','.out']]
        for p in candidates:
            assert p.resolve().is_relative_to(previous.resolve())
            for part in [p,*p.parents]:
                if part==OUT.parent:break
                assert not part.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            previous_loose+=p.stat().st_size;p.unlink()
        previous_cleanup['loose_bytes']=previous_loose
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages','certificates','source_iterations','inventory','cases']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups',r.get('passed_groups')) for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose,previous_checked_build=previous_cleanup),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Frozen outliers validated; checked executables removed',flush=True)


if __name__=='__main__':main()
