"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_lof_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='baf369a9';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    name='src/sklearn_outlier_bridge.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(' use sklearn_outlier,only:local_outlier_factor\n','').replace(' use sklearn_neighbor_metric_params,only:neighbor_metric_parameters\n','')
    text=text.replace(',outlier_method_supported,outlier_response_mutable','').replace('  type is(local_outlier_factor);ok=.true.\n','').replace('  type(local_outlier_factor)::lof_fresh\n','')
    text=text.replace('EllipticEnvelope, LocalOutlierFactor and composition','EllipticEnvelope and composition')
    for pattern in [r'^ recursive logical function outlier_method_supported.*?^ end function\n',r'^ function outlier_response_mutable.*?^ end function\n']:
        assert len(re.findall(pattern,text,re.M|re.S))==1;text=re.sub(pattern,'',text,flags=re.M|re.S)
    pattern=r'^  type is\(local_outlier_factor\)\n.*?(?=^  class default;)'
    assert len(re.findall(pattern,text,re.M|re.S))==4;text=re.sub(pattern,'',text,flags=re.M|re.S)
    assert text==old(name),'unreviewed existing outlier adapter change'
    name='src/sklearn_mixture_protocol.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('only:outlier_method_supported','only:outlier_supported').replace("outlier_method_supported(model,'predict')",'outlier_supported(model)')
    assert text==old(name)
    name='src/sklearn_pipeline.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('outlier_method_supported,outlier_response_mutable,','')
    text=text.replace('.or.manifold_fit_supported(model).or.outlier_leaf(model)','.or.manifold_fit_supported(model)')
    text=text.replace("outlier_method_supported(model,'fit_predict')",'outlier_leaf(model)')
    text=text.replace("name=='decision_function'.and.outlier_method_supported(model,name)","name=='decision_function'")
    text=text.replace('outlier_response_mutable(', 'outlier_response(')
    assert text==old(name),'unreviewed pipeline change'
    name='src/sklearn_feature_composition.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('outlier_method_supported,','').replace("ok=outlier_method_supported(model,'score_samples');return",'ok=.true.;return')
    assert text==old(name)
    name='src/sklearn_search_adapters.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace('outlier_method_supported,','').replace('  use sklearn_outlier,only:local_outlier_factor\n','')
    text=text.replace("    type is(local_outlier_factor);pairwise=model%metric=='precomputed'.and..not.allocated(model%metric_object)\n",'')
    text=text.replace("available=outlier_method_supported(model,'decision_function');return",'available=.true.;return')
    assert text==old(name)
    name='src/sklearn_metric_scorers.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(',outlier_method_supported','')
    text=text.replace("  if(outlier_supported(model))then\n   ok=outlier_method_supported(model,method);return\n  end if\n",'')
    anchor="  if(method/='predict_proba'.and.method/='decision_function')return\n"
    text=text.replace(anchor,anchor+"  if(outlier_supported(model))then\n   ok=method=='decision_function';return\n  end if\n",1)
    text=text.replace("   call require((method=='predict'.or.method=='decision_function').and.outlier_method_supported(model,method), &\n    'outlier scorer requires an available predict or decision_function')","   call require(method=='predict'.or.method=='decision_function','outlier scorer requires predict or decision_function')")
    assert text==old(name),'unreviewed metric scorer change'
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed==set(reviewed),changed
    return dict(baseline=baseline,numerical_kernels_unchanged=True,existing_outlier_branches_unchanged=True,mode_aware_method_capabilities=True,source_sha256=reviewed)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_lof_composition','compare_lof_composition','compare_oneclass_composition','compare_sparse_lof','compare_sparse_neighbors','check_lof_composition_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_lof_composition','reference_lof_composition',[]),('oneclass','compare_oneclass_composition','reference_oneclass_composition',[]),('storage','compare_sparse_lof','reference_sparse_lof_driver',[]),('guards','check_lof_composition_guards','test_lof_composition',['--reference-executable',str(bins['reference_lof_composition'])])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['composition','oneclass']:assert r['status']=='passed'
        elif label=='storage':assert r['verification_complete'] and not r['differences']
        else:assert r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','oneclass.in','oneclass.out','guards.scorer.in','guards.scorer.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages','certificates','source_iterations','inventory']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups',r.get('passed_groups')) for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('LocalOutlierFactor composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
