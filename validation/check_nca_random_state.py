"""NCA stream/initialization integration, PCA relocation audit and safe cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_nca_random_state as cfg
from audit_pca_module import audit
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    preserved=audit()
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    scripts=['check_nca_random_state','compare_nca_random_state','audit_pca_module','compare_nca',
             'check_nca_invalid_inputs','compare_pca_random_state','compare_pca_solvers','compare_pca_sparse',
             'compare_gp_kernels','compare_function_transformer']
    frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
    def run(script,exe,args,name):
        with (OUT/(name+'.log')).open('w') as log:
            proc=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),
                                 '--executable',str(bins[exe]),*map(str,args)],cwd=ROOT,env=env,
                                stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
        print(name,'PASS',flush=True)
    run('compare_nca_random_state','reference_nca_random_state',['--report',OUT/'direct.json'],'direct')
    direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed' and not direct['failures']
    run('compare_nca','reference_nca_driver',['--report',OUT/'retained_nca.json'],'retained_nca')
    nca=json.loads((OUT/'retained_nca.json').read_bytes());assert all(c['passed'] for c in nca['checks'])
    run('check_nca_invalid_inputs','nca_invalid_driver',['--report',OUT/'invalid.json'],'invalid')
    invalid=json.loads((OUT/'invalid.json').read_bytes());assert all(c['passed'] for c in invalid['checks'])
    run('compare_pca_random_state','reference_pca_random_state',['--report',OUT/'pca_streams.json'],'pca_streams')
    pca=json.loads((OUT/'pca_streams.json').read_bytes());assert not pca['failures']
    run('compare_pca_solvers','reference_pca_solvers_driver',['--results-dir',OUT],'pca_solvers')
    dense=json.loads((OUT/'pca_solvers_checked.json').read_bytes())
    rejected=json.loads((OUT/'pca_solvers_invalid_checked.json').read_bytes())
    assert all(c['passed'] for c in dense['checks']+rejected['checks'])
    run('compare_pca_sparse','reference_pca_sparse_driver',['--report',OUT/'pca_sparse.json'],'pca_sparse')
    sparse=json.loads((OUT/'pca_sparse.json').read_bytes());assert not sparse['failures']
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    assert audit()==preserved
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-nca-random-state-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,
                preserved_pca=preserved,direct={k:direct[k] for k in ['configurations','fits','groups','pca_solvers','max_absolute_errors','versions']},
                lda_row_sign_adaptations=len(direct['lda_row_sign_adaptations']),
                retained_nca=dict(fixtures=nca['fixtures'],groups=len(nca['checks']),
                                  direct_fits=sum(c['direct'] for c in nca['fit_comparisons']),
                                  certified_fits=sum(not c['direct'] for c in nca['fit_comparisons']),rejections=len(invalid['checks'])),
                retained_pca=dict(stream_configs=pca['configurations'],stream_fits=pca['fits'],
                                  dense_fixtures=dense['fixtures'],core_fixtures=dense['core_fixtures'],
                                  rejections=len(rejected['checks']),sparse_cases=sparse['configurations']),inputs=frozen,
                cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NCA streams/PCA dispatch PASS; owned build removed',flush=True)

if __name__=='__main__':main()
