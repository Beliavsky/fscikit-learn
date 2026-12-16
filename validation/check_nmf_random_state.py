"""Validate NMF borrowed streams and existing algorithms, then remove owned builds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,shutil,stat,subprocess,sys,tempfile
import build_nmf_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    scripts=['check_nmf_random_state','compare_nmf_random_state','compare_nmf_cd','compare_nmf_mu',
             'compare_nmf_sparse','compare_minibatch_nmf','compare_gp_kernels','compare_truncated_sparse','compare_function_transformer']
    frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
    preserved={}
    for name in ['sklearn_nmf_mu','sklearn_nmf_sparse_data','sklearn_nmf_reconstruction','sklearn_randomized_svd_core','sklearn_legacy_rng']:
        prior=subprocess.run(['git','show','1d13c1b1:src/'+name+'.f90'],cwd=ROOT,capture_output=True,check=True).stdout
        assert prior.replace(b'\r\n',b'\n')==(ROOT/'src'/(name+'.f90')).read_bytes().replace(b'\r\n',b'\n'),name
        preserved[name]=sha(ROOT/'src'/(name+'.f90'))
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
    def run(script,exe,name,extra=()):
        with (OUT/(name+'.log')).open('w') as log:
            proc=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),
                                 '--report',str(OUT/(name+'.json')),*map(str,extra)],cwd=ROOT,env=env,
                                stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
        print(name,'PASS',flush=True)
    run('compare_nmf_random_state','reference_nmf_random_state','direct')
    direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed' and not direct['failures']
    tasks=[('compare_nmf_cd','reference_nmf_cd_driver','cd',['--profile','checked']),
           ('compare_nmf_mu','reference_nmf_mu_driver','mu',['--profile','checked']),
           ('compare_nmf_sparse','reference_nmf_sparse_driver','sparse',[]),
           ('compare_minibatch_nmf','reference_minibatch_nmf_driver','mini',['--results-dir',OUT])]
    # Independent reports and input paths; each subprocess uses one BLAS/OMP thread.
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(run,*task) for task in tasks]
        for job in jobs:job.result()
    cd=json.loads((OUT/'cd.json').read_bytes());mu=json.loads((OUT/'mu.json').read_bytes())
    sparse=json.loads((OUT/'sparse.json').read_bytes());mini=json.loads((OUT/'mini.json').read_bytes())
    assert not sparse['failures']
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-nmf-random-state-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    loose_bytes=0
    for name in ['sparse.in','sparse.out','minibatch_nmf_input.txt','minibatch_nmf_output.txt']:
        p=OUT/name
        if p.exists():
            assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            loose_bytes+=p.stat().st_size;p.unlink()
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,
                direct={k:direct[k] for k in ['configurations','fits','groups','max_absolute_errors','versions']},
                retained=dict(cd_fixtures=cd['fixtures'],cd_groups=len(cd['checks']),cd_rejections=len(cd['rejections']),
                              cd_roundoff_certificates=len(cd['roundoff_stopping_certificates']),
                              mu_fixtures=mu['fixtures'],mu_groups=len(mu['checks']),mu_rejections=len(mu['rejections']),
                              mu_certificates=len(mu['certificates']),sparse_cases=sparse['configurations'],mini_checks=len(mini['checks'])),
                preserved_numerics=dict(baseline='1d13c1b1',modules=preserved),inputs=frozen,
                cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose_bytes),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NMF shared initialization/solving/transform streams PASS; owned build removed',flush=True)

if __name__=='__main__':main()
