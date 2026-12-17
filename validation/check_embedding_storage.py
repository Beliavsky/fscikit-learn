"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_embedding_storage as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    name='src/sklearn_tree_embedding.f90'
    prior=subprocess.run(['git','show','ab41484b:'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    text=(ROOT/name).read_text()
    text=text[:text.index('  function embedding_transform_sparse')]+ 'end module\n'
    text=text.replace('! Dense/CSR/CSC-input RandomTreesEmbedding,','! Dense/CSR RandomTreesEmbedding,',1)
    text=text.replace('use sklearn_tree, only: extra_tree_regressor,prepare_tree_training_csc,prepare_tree_queries,check_tree_queries','use sklearn_tree, only: extra_tree_regressor',1)
    text=text.replace('  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc,csr_active_prefix\n','')
    methods={'fit':'embedding_fit','transform':'embedding_transform','fit_transform':'embedding_fit_transform','transform_csr':'embedding_transform_csr','fit_transform_csr':'embedding_fit_transform_csr','apply':'embedding_apply','decision_path':'embedding_path','decision_path_csr':'embedding_path_csr'}
    for method,proc in methods.items():
        added='    procedure,private::'+method+'_dense=>'+proc+','+method+'_sparse=>'+proc+'_sparse,'+method+'_csc=>'+proc+'_csc\n    generic::'+method+'=>'+method+'_dense,'+method+'_sparse,'+method+'_csc'
        assert text.count(added)==1;text=text.replace(added,'    procedure :: '+method+'=>'+proc,1)
    start=text.index('  subroutine embedding_fit(');end=text.index('  subroutine embedding_fit_body',start)
    text=text[:start]+text[end:]
    text=text.replace('embedding_fit_body(self,x,sample_weight,random_state,csr_input,csc_input)','embedding_fit(self,x,sample_weight,random_state)',1)
    text=text.replace('    type(csr_matrix),optional,intent(in)::csr_input\n    type(csc_matrix),optional,intent(in)::csc_input\n    type(csc_matrix)::design\n','',1)
    text=text.replace("    if(present(csr_input))then\n      n=csr_input%n_rows;p=csr_input%n_cols\n    else if(present(csc_input))then\n      n=csc_input%n_rows;p=csc_input%n_cols\n    end if\n",'',1)
    text=text.replace("    if(present(csr_input))then\n      design=prepare_tree_training_csc(csc_from_csr(csr_input),n)\n    else if(present(csc_input))then\n      design=prepare_tree_training_csc(csc_input,n)\n    else\n",'',1)
    text=text.replace('    end do\n    end if\n    if(present(sample_weight)) then','    end do\n    if(present(sample_weight)) then',1)
    text=text.replace("      if(present(csr_input).or.present(csc_input))then\n        call trees(i)%fit(design,self%random_target_,sample_weight)\n      else\n        call trees(i)%fit(x,self%random_target_,sample_weight)\n      end if",'      call trees(i)%fit(x,self%random_target_,sample_weight)',1)
    text=text.replace("    if(present(csr_input))then\n      leaves=self%apply(csr_input)\n    else if(present(csc_input))then\n      leaves=self%apply(csc_input)\n    else\n      leaves=self%apply(x)\n    end if",'    leaves=self%apply(x)',1)
    assert text==prior,'unexpected numerical or existing-method change'
    changed=subprocess.run(['git','diff','--name-only','ab41484b','--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    assert changed==[name],changed
    return dict(baseline='ab41484b',source_sha256=sha(ROOT/name),existing_dense_and_numerical_kernels_unchanged=True)


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_embedding_storage','compare_embedding_storage','compare_embedding_streams','compare_tree_embedding','compare_embedding_missing','check_embedding_storage_memory','check_tree_embedding_sparse','check_minibatch_sparse_memory','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('storage','compare_embedding_storage','reference_embedding_storage',[]),('streams','compare_embedding_streams','reference_embedding_streams',[]),('legacy','compare_tree_embedding','reference_tree_embedding_driver',['--extended']),('missing','compare_embedding_missing','reference_tree_embedding_driver',[]),('input_memory_guards','check_embedding_storage_memory','test_embedding_storage',[]),('memory_guards','check_tree_embedding_sparse','test_tree_embedding_sparse',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='storage':assert r['status']=='passed' and r['workflows']==1120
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
    for name in ['storage.in','storage.out','streams.in','streams.out']:
        p=OUT/name
        assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Embedding sparse input validated; checked executables removed',flush=True)


if __name__=='__main__':main()
