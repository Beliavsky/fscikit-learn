"""Checked PCA public stream integration, retained audits and bounded cleanup."""
from pathlib import Path
import json, os, shutil, stat, subprocess, sys, tempfile
import build_pca_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    scripts=['check_pca_random_state','compare_pca_random_state','compare_pca_solvers','compare_pca_sparse','compare_gp_kernels','compare_function_transformer']
    frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
    def run(script,exe,args,name):
        with (OUT/(name+'.log')).open('w') as log:
            proc=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),
                                 '--executable',str(bins[exe]),*map(str,args)],cwd=ROOT,env=env,
                                stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
    run('compare_pca_random_state','reference_pca_random_state',['--report',OUT/'direct.json'],'direct')
    direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed' and not direct['failures']
    print('Borrowed-stream PCA:',direct['configurations'],'configurations,',direct['fits'],'fits PASS',flush=True)
    run('compare_pca_solvers','reference_pca_solvers_driver',['--results-dir',OUT],'retained_solvers')
    dense=json.loads((OUT/'pca_solvers_checked.json').read_bytes())
    rejections=json.loads((OUT/'pca_solvers_invalid_checked.json').read_bytes())
    assert all(c['passed'] for c in dense['checks']+rejections['checks'])
    print('Retained dense solver and rejection comparisons PASS',flush=True)
    run('compare_pca_sparse','reference_pca_sparse_driver',['--report',OUT/'retained_sparse.json'],'retained_sparse')
    sparse=json.loads((OUT/'retained_sparse.json').read_bytes());assert not sparse['failures']
    print('Retained sparse comparisons PASS',flush=True)
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-pca-random-state-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,
                direct={k:direct[k] for k in ['configurations','fits','groups','selected_solvers','max_absolute_errors','versions']},
                retained_sparse_configurations=sparse['configurations'],
                retained_dense=dict(fixtures=dense['fixtures'],core_fixtures=dense['core_fixtures'],groups=len(dense['checks']),rejections=len(rejections['checks'])),inputs=frozen,package_inputs=len(package['inputs']),
                cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PCA borrowed streams PASS; owned build removed',flush=True)

if __name__=='__main__':main()
