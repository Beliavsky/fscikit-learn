"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_envelope_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='a5411f1c';reviewed={}
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    name='src/sklearn_outlier_bridge.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(' use sklearn_robust_covariance,only:elliptic_envelope\n','').replace(',outlier_score_supported','').replace('  type is(elliptic_envelope);ok=.true.\n','').replace('  type(elliptic_envelope)::envelope_fresh\n','')
    text=text.replace('OneClassSVM, EllipticEnvelope and composition','OneClassSVM and composition')
    pattern=r'^ recursive logical function outlier_score_supported.*?^ end function\n'
    assert len(re.findall(pattern,text,re.M|re.S))==1;text=re.sub(pattern,'',text,flags=re.M|re.S)
    pattern=r'^  type is\(elliptic_envelope\)\n.*?(?=^  class default;)'
    assert len(re.findall(pattern,text,re.M|re.S))==4;text=re.sub(pattern,'',text,flags=re.M|re.S)
    assert text==old(name),'unreviewed existing outlier adapter change'
    name='src/sklearn_pipeline.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(',outlier_score_supported','').replace('.or.outlier_score_supported(self)','')
    text=text.replace("    case('outlier_score')\n      if(self%steps(n)%action=='model'.and.allocated(self%steps(n)%model))ok=outlier_score_supported(self%steps(n)%model)\n",'')
    pattern=r"^    if\(outlier_score_supported\(self%steps\(n\)%model\)\)then\n      response=class_response_storage(?:_mutable)?\(self%steps\(n\)%model,z,'predict'\)\n      value=accuracy_score\(y,response%values,sample_weight=sample_weight\);return\n    end if\n"
    assert len(re.findall(pattern,text,re.M))==4;text=re.sub(pattern,'',text,flags=re.M)
    assert text==old(name),'unreviewed pipeline change'
    name='src/sklearn_search_adapters.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
    text=text.replace(',outlier_score_supported','').replace('.or.outlier_score_supported(model)','')
    pattern=r"^    if\(scoring=='auto'\.and\.outlier_score_supported\(model\)\)then\n.*?^    end if\n"
    assert len(re.findall(pattern,text,re.M|re.S))==1;text=re.sub(pattern,'',text,flags=re.M|re.S)
    assert text==old(name),'unreviewed search change'
    name='src/sklearn_robust_covariance.f90';text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name);previous=old(name)
    a=previous.index('    value=accuracy_score(y,labels)',previous.index('function envelope_score'));b=previous.index('  end function',a)
    assert text.replace('    value=accuracy_score(y,labels,sample_weight=sample_weight)\n',previous[a:b])==previous,'unreviewed covariance change'
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed==set(reviewed),changed
    return dict(baseline=baseline,covariance_fitting_unchanged=True,existing_outlier_adapters_unchanged=True,score_uses_common_accuracy_metric=True,source_sha256=reviewed)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_envelope_composition','compare_envelope_composition','compare_oneclass_composition','compare_robust_covariance','check_envelope_composition_guards','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_envelope_composition','reference_envelope_composition',[]),('oneclass','compare_oneclass_composition','reference_oneclass_composition',[]),('covariance','compare_robust_covariance','reference_robust_covariance_driver',[]),('guards','check_envelope_composition_guards','test_envelope_composition',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['composition','oneclass']:assert r['status']=='passed'
        elif label=='covariance':assert all(c['passed'] for c in r['checks'])
        else:assert r['passed']
        results[label]=r;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for name,meta in package['binaries'].items():
        p=Path(name)
        assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['composition.in','composition.out','oneclass.in','oneclass.out','covariance.in','covariance.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls','actual','expected','cases','stages','certificates','source_iterations']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('EllipticEnvelope composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
