"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_embedding_composition as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    baseline='e53e30a0';reviewed={}
    def old(name):
        return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    import re
    files=['src/sklearn_tree_embedding.f90','src/sklearn_feature_composition.f90','src/sklearn_search_adapters.f90','src/sklearn_pipeline.f90']
    for name in files:
        text=(ROOT/name).read_text();reviewed[name]=sha(ROOT/name)
        if name.endswith('sklearn_tree_embedding.f90'):
            text=text.replace('warm_start=.false.,sparse_output=.true.','warm_start=.false.')
        elif name.endswith('sklearn_feature_composition.f90'):
            text=text.replace('  use sklearn_embedding_composition,only:embedding_supported,embedding_fit_map,embedding_map,embedding_names,reset_embedding\n','')
            text=text.replace('    call reset_embedding(model,handled);if(handled)return\n','')
            pattern=r'^    if\(embedding_supported\(model\)\)then\n.*?^    end if\n'
            assert len(re.findall(pattern,text,re.M|re.S))==10
            text=re.sub(pattern,'',text,flags=re.M|re.S)
        elif name.endswith('sklearn_search_adapters.f90'):
            text=text.replace('  use sklearn_embedding_composition,only:reset_embedding,set_embedding_parameter\n  use sklearn_tree_embedding,only:random_trees_embedding\n','')
            text=text.replace('    call reset_embedding(model,handled);if(handled)return\n','')
            text=text.replace('    call set_embedding_parameter(model,name,value,done);if(done)return\n','')
            text=text.replace('    type is(random_trees_embedding)\n      call model%fit(x,sample_weight);return\n','')
        else:
            text=text.replace('  use sklearn_embedding_composition,only:embedding_supported,embedding_fit_map\n','')
            added="        if(i==n.and.embedding_supported(step%model))then\n          discard=embedding_fit_map(step%model,work,names,transform_final,weights)\n          if(transform_final)then\n            call move_composition(discard,work);step%output_width_=work%n_cols()\n          end if\n          cycle\n        end if\n"
            assert text.count(added)==1;text=text.replace(added,'')
        assert text==old(name),('unreviewed production change',name)
    added='src/sklearn_embedding_composition.f90';reviewed[added]=sha(ROOT/added)
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed-{added}==set(files),changed
    return dict(baseline=baseline,source_sha256=reviewed,numerical_kernels_unchanged=True)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_embedding_composition','compare_embedding_composition','compare_embedding_storage','compare_embedding_streams','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('composition','compare_embedding_composition','reference_embedding_composition',[]),('storage','compare_embedding_storage','reference_embedding_storage',[]),('streams','compare_embedding_streams','reference_embedding_streams',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='composition':assert r['status']=='passed' and r['configurations']==384
        elif label=='storage':assert r['status']=='passed' and r['workflows']==1120
        elif label=='input_memory_guards':assert r['passed'] and len(r['guards'])==108 and len(r['memory'])==2
        elif label=='streams':assert r['status']=='passed' and r['workflows']==576
        elif label=='memory_guards':assert r['passed'] and len(r['guards'])==17
        else:assert r['checks'] and all(c['passed'] for c in r['checks'])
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
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Embedding composition validated; checked executables removed',flush=True)


if __name__=='__main__':main()
