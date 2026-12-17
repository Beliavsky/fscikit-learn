"""Review stream plumbing, compare actual sklearn and clean owned artifacts."""
from pathlib import Path
import json, os, stat, subprocess, sys
import build_isolation_storage as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def audit():
    import re
    baseline='17861f09'
    def old(name):return subprocess.run(['git','show',baseline+':'+name],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    name='src/sklearn_tree.f90';text=(ROOT/name).read_text()
    added='  interface fit_isolation_tree\n    module procedure fit_isolation_tree_dense,fit_isolation_tree_csc\n  end interface\n'
    assert text.count(added)==1;text=text.replace(added,'')
    pattern=r'^  subroutine fit_isolation_tree_csc\(.*?^  end subroutine\n'
    assert len(re.findall(pattern,text,re.M|re.S))==1
    text=re.sub(pattern,'',text,flags=re.M|re.S).replace('subroutine fit_isolation_tree_dense(','subroutine fit_isolation_tree(')
    assert text==old(name),'tree kernel changes exceed reviewed unchecked sparse wrapper'
    name='src/sklearn_isolation_forest.f90';text=(ROOT/name).read_text()
    text=text[:text.index('  function float_csc')]+ 'end module\n'
    text=text.replace('  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc,csr_active_prefix\n  use,intrinsic::iso_fortran_env,only:int64\n','')
    text=text.replace('    procedure,private::fit_dense=>fit,fit_csr,fit_csc\n    generic::fit=>fit_dense,fit_csr,fit_csc','    procedure :: fit')
    text=text.replace('    procedure,private::fit_predict_dense=>fit_predict,fit_predict_csr,fit_predict_csc\n    generic::fit_predict=>fit_predict_dense,fit_predict_csr,fit_predict_csc','    procedure :: fit_predict')
    for method,proc in [('score_samples','score_samples_csc'),('decision_function','decision_csc'),('predict','predict_csc')]:
        text=text.replace('    procedure::'+proc+'\n','').replace(','+proc+'\n','\n')
    a=text.index('  subroutine fit(');b=text.index('  subroutine fit_body',a);text=text[:a]+text[b:]
    text=text.replace('subroutine fit_body(self,x,sample_weight,random_state,sparse_input)','subroutine fit(self,x,sample_weight,random_state)',1)
    text=text.replace('    type(csc_matrix),optional,intent(in)::sparse_input\n    type(csc_matrix)::design,selected\n','',1)
    text=text.replace('    real(dp),allocatable::z(:,:),y(:),w(:),tree_weights(:)','    real(dp) :: z(size(x,1),size(x,2)),y(size(x,1)),w(size(x,1)),tree_weights(size(x,1))',1)
    init='    if(present(sparse_input))then\n      design=float_csc(sparse_input);n=design%n_rows;p=design%n_cols\n      allocate(z(0,p))\n    else\n      z=float_features(x);n=size(x,1);p=size(x,2)\n    end if\n    allocate(y(n),w(n),tree_weights(n))'
    assert text.count(init)==1;text=text.replace(init,'    z=float_features(x); n=size(x,1); p=size(x,2)',1)
    tree='      if(present(sparse_input))then\n        selected=csc_columns(design,features(k)%values)\n        call fit_isolation_tree(trees(k),selected,y,tree_weights)\n      else\n        call fit_isolation_tree(trees(k),z(:,features(k)%values),y,tree_weights)\n      end if'
    assert text.count(tree)==1;text=text.replace(tree,'      call fit_isolation_tree(trees(k),z(:,features(k)%values),y,tree_weights)',1)
    score='      if(present(sparse_input))then\n        scores=self%score_samples(csr_from_csc(design))\n      else\n        scores=self%score_samples(z)\n      end if\n      order=argsort(scores);position=1+(n-1)*self%contamination'
    assert text.count(score)==1;text=text.replace(score,'      scores=self%score_samples(z); order=argsort(scores); position=1+(n-1)*self%contamination',1)
    text=text.replace("    call require(x%n_rows>0.and.x%n_cols>0,'IsolationForest CSR features must be nonempty')\n    z=csr_active_prefix(x)","    call x%validate()\n    call require(x%n_rows>0.and.x%n_cols>0,'IsolationForest CSR features must be nonempty')",1)
    text=text.replace('    z%data=real(real(z%data,real32),dp);z=svm_sorted(z)','    z=x;z%data=real(real(x%data,real32),dp);z=svm_sorted(z)',1)
    assert text==old(name),'controller changes exceed reviewed storage dispatch'
    changed=set(subprocess.run(['git','diff','--name-only',baseline,'--','src'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines())
    assert changed=={'src/sklearn_tree.f90',name},changed
    return dict(baseline=baseline,numerical_kernels_unchanged=True,source_sha256={f:sha(ROOT/f) for f in changed})


def main():
    reviewed=audit();package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_isolation_storage','compare_isolation_storage','compare_isolation_streams','compare_isolation_csr','compare_isolation_missing','compare_embedding_storage','check_isolation_storage_memory','check_minibatch_sparse_memory','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    results={}
    jobs=[('storage','compare_isolation_storage','reference_isolation_storage',[]),('streams','compare_isolation_streams','reference_isolation_streams',[]),('csr','compare_isolation_csr','reference_isolation_csr_driver',[]),('memory','check_isolation_storage_memory','test_isolation_storage',[])]
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-4500:])
        r=json.loads((OUT/(label+'.json')).read_bytes())
        if label in ['storage','streams']:assert r['status']=='passed'
        elif label=='csr':assert r['verification_complete']
        else:assert r['passed']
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
    folder=OUT/'csr_io';assert folder.resolve().parent==OUT.resolve() and not folder.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    for name in ['input.txt','output.txt']:
        p=folder/name;assert p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    folder.rmdir()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit=reviewed,inputs=frozen,
                results={label:{k:v for k,v in r.items() if k not in ['records','checks','controls']} for label,r in results.items()},
                groups={label:len(r['checks']) if 'checks' in r else r.get('groups') for label,r in results.items()},
                cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('IsolationForest sparse fitting validated; checked executables removed',flush=True)


if __name__=='__main__':main()
