"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_isolation_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='b7c56c05';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    files=['sklearn_mixture_protocol','sklearn_feature_composition','sklearn_pipeline','sklearn_search_adapters','sklearn_search','sklearn_metric_scorers']
    for stem in files:
        name='src/'+stem+'.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
        text=re.sub(r'^  ?use sklearn_isolation_bridge,only:.*\n','',text,flags=re.M)
        if stem=='sklearn_mixture_protocol':text=text.replace('.or.outlier_supported(model)','')
        elif stem=='sklearn_feature_composition':
            text=text.replace('    call reset_isolation(model,handled);if(handled)return\n','')
            text=text.replace('    if(isolation_leaf(model))then\n      ok=.true.;return\n    end if\n','')
            text=text.replace("    if(isolation_leaf(model))then\n      values=isolation_response(model,x,'score_samples');return\n    end if\n",'')
        elif stem=='sklearn_pipeline':
            text=text.replace('        if(i==n.and.isolation_leaf(step%model))then\n          call fit_isolation_storage(step%model,work,weights,training_labels);cycle\n        end if\n','')
            pattern=r'^    if\(isolation_leaf\(model\)\)then\n.*?^    end if\n'
            assert len(re.findall(pattern,text,re.M|re.S))==4;text=re.sub(pattern,'',text,flags=re.M|re.S)
            text=text.replace("    call require(.not.outlier_supported(self),'IsolationForest pipeline has no default score')\n",'')
            text=text.replace("    case('outlier')\n      if(self%steps(n)%action=='model'.and.allocated(self%steps(n)%model))ok=outlier_supported(self%steps(n)%model)\n",'')
            text=text.replace('.or.isolation_leaf(model)','')
            text=text.replace("        if(isolation_leaf(model))then\n          ok=name=='decision_function';return\n        end if\n",'')
        elif stem=='sklearn_search_adapters':
            text=text.replace('    call reset_isolation(model,handled);if(handled)return\n','').replace('    call set_isolation_parameter(model,name,value,done);if(done)return\n','')
            pattern=r'^    if\(isolation_leaf\(model\)\)then\n.*?^    end if\n'
            assert len(re.findall(pattern,text,re.M|re.S))==5;text=re.sub(pattern,'',text,flags=re.M|re.S)
            text=text.replace("    call require(scoring/='auto'.or..not.outlier_supported(model),'IsolationForest has no default score')\n",'')
            added="    if(outlier_supported(model).and.any(scoring==[character(24)::'roc_auc','average_precision']))then\n      response=search_decisions(model,x)\n      if(scoring=='roc_auc')then\n        value=roc_auc_score(observed,response(:,1),sample_weight=sample_weight)\n      else\n        value=average_precision_score(observed,response(:,1),sample_weight=sample_weight)\n      end if\n      return\n    end if\n"
            assert text.count(added)==1;text=text.replace(added,'')
        elif stem=='sklearn_search':
            text=text.replace('  use sklearn_metrics,only:roc_auc_score,average_precision_score\n','')
            text=text.replace("call require(self%classifier_.or.outlier_supported(self%best_estimator_),'search estimator has no decision_function')","call require(self%classifier_,'search decision_function requires a classifier')")
            added="    if(outlier_supported(model).and.any(scoring==[character(24)::'roc_auc','average_precision']))then\n      if(scoring=='roc_auc')then\n        value=roc_auc_score(observed,response%values(:,1))\n      else\n        value=average_precision_score(observed,response%values(:,1))\n      end if\n      return\n    end if\n"
            assert text.count(added)==1;text=text.replace(added,'')
        else:
            text=text.replace("  if(outlier_supported(model))then\n   ok=method=='decision_function';return\n  end if\n",'')
            text=text.replace("  if(outlier_supported(model))then\n   call require(method=='predict'.or.method=='decision_function','outlier scorer requires predict or decision_function')\n  else if(.not.classifier)then\n   call require(method=='predict','regressor scorer response_method must be predict')\n  end if","  if(.not.classifier)call require(method=='predict','regressor scorer response_method must be predict')")
        assert text==old(name),('unreviewed production change',name)
    added='src/sklearn_isolation_bridge.f90';reviewed[added]=sha(ROOT/added)
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed-{added}=={'src/'+stem+'.f90' for stem in files},changed
    return dict(baseline=baseline,numerical_kernels_unchanged=True,source_sha256=reviewed)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_isolation_composition','compare_isolation_composition','compare_isolation_storage','compare_isolation_streams','compare_embedding_storage','check_isolation_composition_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_isolation_composition','reference_isolation_composition',[]),('storage','compare_isolation_storage','reference_isolation_storage',[]),('streams','compare_isolation_streams','reference_isolation_streams',[]),('guards','check_isolation_composition_guards','test_isolation_composition',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['composition','storage','streams']:assert r['status']=='passed'
        else:assert r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','storage.in','storage.out','streams.in','streams.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('IsolationForest composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
