"""Checked AdaBoost streams, fitting-body audit, retained references and cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_adaboost_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha


def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    frozen=dict(package['inputs'])
    for name in ['check_adaboost_streams','compare_adaboost_streams','compare_adaboost_cart','compare_adaboost_regression','compare_image_graph','sklearn_tree_runtime']:
        p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in frozen.items())
    reviewed={};loops={}
    for file,names,core,loop in [
        ('sklearn_adaboost.f90',['ada_fit','ada_fit_core','ada_fit_csr','ada_fit_csc'],'ada_fit_core','    do t=1,self%n_estimators'),
        ('sklearn_adaboost_regression.f90',['fit','fit_core','fit_csr','fit_csc'],'fit_core','    do k=1,self%n_estimators')]:
        prior=subprocess.run(['git','show','446d5266:src/'+file],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
        current=(ROOT/'src'/file).read_text()
        for name in names:
            pattern=r'^  subroutine '+name+r'\(.*?^  end subroutine'
            old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0]
            reviewed[file+':'+name]=hashlib.sha256(new.encode()).hexdigest()
            if name==core:
                a=old[old.index(loop):];b=new[new.index(loop):];assert a==b
                loops[file]=hashlib.sha256(a.encode()).hexdigest()
            current=current.replace(new,old)
        assert current==prior,('non-fitting AdaBoost code changed',file)
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    jobs=[('streams','compare_adaboost_streams','reference_adaboost_streams',[]),
          ('classifier','compare_adaboost_cart','reference_adaboost_cart_driver',['--profile','checked']),
          ('regressor','compare_adaboost_regression','reference_adaboost_regression_driver',[])]
    results={}
    for label,script,exe,extra in jobs:
        with (OUT/(label+'.log')).open('w') as log:
            process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))]+extra,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert process.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-5000:])
        result=json.loads((OUT/(label+'.json')).read_bytes())
        if label=='streams':assert result['status']=='passed'
        elif label=='classifier':assert result['start_fixture']==0 and result['checks']
        else:assert result['checks'] and all(c['passed'] for c in result['checks'])
        results[label]=result;print(label,'PASS',flush=True)
    assert all(sha(p)==h for p,h in frozen.items())
    count=total=loose=0
    for path,meta in package['binaries'].items():
        p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
        count+=1;total+=p.stat().st_size;p.unlink()
    (OUT/'checked_binaries').rmdir()
    for name in ['streams.in','streams.out','regressor.in','regressor.actual.txt']:
        p=OUT/name;assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        loose+=p.stat().st_size;p.unlink()
    assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
    report=dict(status='passed',native_suites=cfg.TESTS,audit_baseline='446d5266',reviewed_fit_sha256=reviewed,unchanged_training_loop_sha256=loops,
                direct={k:v for k,v in results['streams'].items() if k!='records'},
                retained_classifier={k:v for k,v in results['classifier'].items() if k not in ['checks','inventories']},retained_classifier_groups=len(results['classifier']['checks']),
                retained_regressor={k:v for k,v in results['regressor'].items() if k not in ['checks','records']},retained_regressor_groups=len(results['regressor']['checks']),
                inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('AdaBoost streams validated; staged executables removed',flush=True)


if __name__=='__main__':main()
