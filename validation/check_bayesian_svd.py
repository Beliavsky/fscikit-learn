"""Checked public BayesianRidge oracle, integration and bounded-memory validation."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_bayesian_svd as cfg

ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    before=subprocess.check_output(['git','show','8ffb73d3:src/sklearn_bayesian_ridge_core.f90'],cwd=ROOT).decode()
    changes=[
        ('use sklearn_common,only:dp,require,check_xy,check_x,dense_svd',
         'use sklearn_common,only:dp,require,check_xy,check_x\n  use sklearn_bayesian_svd,only:bayesian_economy_svd\n  use sklearn_ridge_estimator_core,only:column_means'),
        ('s(:),u(:,:),v(:,:),eigen(:)','s(:),u(:,:),v(:,:),vt(:,:),eigen(:)'),
        ('x_offset(p),s(p),u(n,p),v(p,p),eigen(k)','x_offset(p),eigen(k)'),
        ('do j=1,p\n        x_offset(j)=numpy_sum(weight*x(:,j))/mass\n      end do',
         'x_offset=column_means(x,sample_weight)'),
        ('call dense_svd(xc,s,u,v);eigen=s(:k)**2',
         'call bayesian_economy_svd(xc,s,u,vt);v=transpose(vt);eigen=s**2')]
    expected=before
    for old,new in changes:
        assert expected.count(old)==1;expected=expected.replace(old,new)
    assert expected==(ROOT/'src/sklearn_bayesian_ridge_core.f90').read_text()
    package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
    assert all(sha(p)==h for p,h in package['inputs'].items())
    assert all(sha(p)==m['sha256'] for p,m in package['binaries'].items())
    binaries={Path(p).stem:Path(p) for p in package['binaries']}
    scripts=['check_bayesian_svd.py','compare_bayesian_ridge.py','compare_bayesian_nullspace.py',
             'check_bayesian_ridge.py','compare_ransac_direct_regressors.py','check_bayesian_svd_memory.py']
    validators={str(ROOT/'validation'/p):sha(ROOT/'validation'/p) for p in scripts}
    provenance=json.loads((ROOT/'vendor/lapack-svd/SCIPY-SVD-PROVENANCE.json').read_text())
    normalized=lambda p:hashlib.sha256(Path(p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert normalized(ROOT/provenance['local'])==provenance['local_sha256_normalized_lf']
    assert normalized(ROOT/provenance['original']['local'])==provenance['source_sha256']
    report=dict(status='running',validators=validators,checks=[],package=package,
                core_audit=dict(baseline='8ffb73d3',exact_replacements=len(changes),other_statements_unchanged=True),
                provenance_sha256=sha(ROOT/'vendor/lapack-svd/SCIPY-SVD-PROVENANCE.json'))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(script,args,label):
        save();print('Checking '+label,flush=True)
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run([sys.executable,str(ROOT/'validation'/script),*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        report['checks'].append(dict(name=label,returncode=p.returncode));save()
        if p.returncode:
            report.update(status='failed',failure=label);save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-5000:])
    run('compare_bayesian_ridge.py',['--executable',binaries['reference_bayesian_ridge_driver'],'--report',OUT/'controls.json'],'controls')
    run('compare_bayesian_ridge.py',['--executable',binaries['reference_bayesian_ridge_driver'],'--report',OUT/'history.json','--history-grid'],'history')
    run('compare_bayesian_nullspace.py',[],'nullspace')
    run('check_bayesian_ridge.py',['--executable',binaries['reference_bayesian_invalid_driver'],'--report',OUT/'guards.json'],'guards')
    run('compare_ransac_direct_regressors.py',['--driver',binaries['reference_ransac_direct_regressors_driver'],'--output-dir',OUT/'retained_ransac'],'retained_ransac')
    run('check_bayesian_svd_memory.py',['--executable',binaries['test_bayesian_svd_memory'],'--report',OUT/'memory.json'],'memory')
    assert all(sha(p)==h for p,h in validators.items())
    assert all(sha(p)==h for p,h in package['inputs'].items())
    assert all(sha(p)==m['sha256'] for p,m in package['binaries'].items())
    # Delete only owned, bounded, non-reparse artifacts after every check passed.
    count=total=0
    folder=OUT/'checked_binaries'
    assert folder.resolve().parent==OUT.resolve() and not folder.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    for name,meta in package['binaries'].items():
        p=Path(name);assert p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        assert sha(p)==meta['sha256'];total+=p.stat().st_size;count+=1;p.unlink()
    folder.rmdir()
    generated=[]
    for stem in ['controls','history','nullspace']:
        generated += [OUT/(stem+suffix) for suffix in ['.in','.out']]
    cases=OUT/'retained_ransac'
    assert cases.resolve().parent==OUT.resolve()
    for base,dirs,files in os.walk(cases):
        for name in dirs+files:
            p=Path(base)/name;assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        for name in files:
            if name in ['input.txt','actual.txt','source.txt','source_error.txt']:generated.append(Path(base)/name)
    for p in generated:
        if p.exists():
            assert p.resolve().is_relative_to(OUT.resolve()) and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            total+=p.stat().st_size;count+=1;p.unlink()
    for base,dirs,files in os.walk(cases,topdown=False):
        p=Path(base)
        if p!=cases and not any(p.iterdir()):p.rmdir()
    report.update(status='passed',artifact_cleanup=dict(files=count,logical_bytes=total,checked_binaries_removed=not folder.exists()))
    save();print('Bayesian SVD public validation PASS; generated artifacts removed',flush=True)

if __name__=='__main__':main()
