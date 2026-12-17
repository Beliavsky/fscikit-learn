"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_embedding_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    name='src/sklearn_tree_embedding.f90'
    prior=subprocess.run(['git','show','ce8751ca:'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    text=(ROOT/name).read_text()
    for proc in ['embedding_fit','embedding_fit_transform','embedding_fit_transform_csr']:
        text=text.replace(proc+'(self,x,sample_weight,random_state)',proc+'(self,x,sample_weight)')
    declaration='    type(legacy_random_state),optional,target,intent(inout)::random_state\n'
    assert text.count(declaration)==3;text=text.replace(declaration,'')
    text=text.replace('    type(legacy_random_state),target::local_rng\n    type(legacy_random_state),pointer::rng','    type(legacy_random_state) :: rng')
    text=text.replace("    if(.not.present(random_state))call require(self%random_state>=0,'tree embedding seed must be nonnegative')","    call require(self%random_state>=0,'tree embedding seed must be nonnegative')")
    setup='''    ! fit_transform draws targets before Forest.fit validates X and weights.
    if(present(random_state))then
      rng=>random_state
    else
      call local_rng%seed(self%random_state);rng=>local_rng
    end if
    self%random_target_=[(rng%uniform(),i=1,n)]
'''
    assert text.count(setup)==1;text=text.replace(setup,'')
    start=text.index("    call require(n>0.and.p>0,'tree embedding training features must be nonempty')")
    end=text.index('    if(present(sample_weight)) then',start)
    validation=text[start:end];text=text[:start]+text[end:]
    text=text.replace('    n=size(x,1);p=size(x,2)\n','    n=size(x,1);p=size(x,2)\n'+validation,1)
    new='''    ! Scalar seeds restart for Forest.fit; borrowed streams continue after y.
    if(.not.present(random_state))call rng%seed(self%random_state)
    ! No-growth warm fits draw targets but skip the seed loop entirely.
    if(self%n_estimators>old)then
      do i=1,old
        ignored=rng%integer_index(2147483647)
      end do
    end if'''
    old='''    call rng%seed(self%random_state)
    self%random_target_=[(rng%uniform(),i=1,n)]
    ! Forest tree seeds start from a fresh scalar-seeded RNG, not the state
    ! advanced while drawing random targets. Warm fits skip all old seed draws.
    call rng%seed(self%random_state)
    do i=1,old
      ignored=rng%integer_index(2147483647)
    end do'''
    assert text.count(new)==1;text=text.replace(new,old)
    text=text.replace('call self%fit(x,sample_weight,random_state)','call self%fit(x,sample_weight)')
    assert text==prior,'unexpected numerical or query change in embedding module'
    changed=subprocess.run(['git','diff','--name-only','ce8751ca','--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    assert changed==[name],changed
    return dict(baseline='ce8751ca',source_sha256=sha(ROOT/name),tree_and_encoding_kernels_unchanged=True)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_embedding_streams','compare_embedding_streams','compare_tree_embedding','compare_embedding_missing','check_tree_embedding_sparse','check_minibatch_sparse_memory','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('streams','compare_embedding_streams','reference_embedding_streams',[]),('legacy','compare_tree_embedding','reference_tree_embedding_driver',['--extended']),('missing','compare_embedding_missing','reference_tree_embedding_driver',[]),('memory_guards','check_tree_embedding_sparse','test_tree_embedding_sparse',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='streams':assert r['status']=='passed' and r['workflows']==576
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
    for name in ['streams.in','streams.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Embedding streams validated; checked executables removed',flush=True)


if __name__=='__main__':main()
