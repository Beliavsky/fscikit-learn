"""CSC NMF integration, strict storage/stage comparisons and safe owned cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_nmf_csc as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    preserved={}
    for name in ['sklearn_nmf_reconstruction','sklearn_minibatch_nmf',
                 'sklearn_randomized_svd_core','sklearn_legacy_rng','sklearn_csc']:
        prior=subprocess.run(['git','show','d541a2b4:src/'+name+'.f90'],cwd=ROOT,capture_output=True,check=True).stdout
        assert prior.replace(b'\r\n',b'\n')==(ROOT/'src'/(name+'.f90')).read_bytes().replace(b'\r\n',b'\n'),name
        preserved[name]=sha(ROOT/'src'/(name+'.f90'))
    prior=subprocess.run(['git','show','d541a2b4:src/sklearn_nmf_sparse_data.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    cross=prior[prior.index('  function nmf_sparse_cross('):]
    assert (ROOT/'src/sklearn_nmf_sparse_data.f90').read_text().endswith(cross)
    prior_mu=subprocess.run(['git','show','d541a2b4:src/sklearn_nmf_mu.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    prefix=prior_mu[:prior_mu.index('  subroutine sparse_update(')]
    assert (ROOT/'src/sklearn_nmf_mu.f90').read_text().startswith(prefix)
    scripts=['check_nmf_csc','compare_nmf_csc','compare_nmf_random_state','compare_nmf_sparse','compare_nmf_cd',
             'compare_gp_kernels','compare_truncated_sparse','compare_function_transformer',
             'check_nmf_csc_memory','check_nmf_sparse_memory']
    frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
    guards={'nan':'CSC decomposition data must be finite','tail_nan':'CSC decomposition data must be finite',
            'pointer':'compressed sparse pointers are out of bounds','negative':'NMF requires nonnegative X',
            'unfitted':'NMF is not fitted','width':'NMF query feature count mismatch',
            'query_tail_negative':'NMF requires nonnegative X','query_cancelled_negative':'NMF requires nonnegative X',
            'csr_cancelled_negative':'NMF requires nonnegative X'}
    for name,message in guards.items():
        run=subprocess.run([str(bins['test_nmf_csc']),name],cwd=ROOT,env=env,text=True,capture_output=True)
        assert run.returncode==1 and message in run.stdout and 'SIGFPE' not in run.stderr and 'Fortran runtime error' not in run.stderr,(name,run.stdout,run.stderr)
    print(len(guards),'CSC/CSR native rejection guards PASS',flush=True)
    def run(script,exe,name):
        with (OUT/(name+'.log')).open('w') as log:
            process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),
                                    '--report',str(OUT/(name+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
        print(name,'PASS',flush=True)
    run('compare_nmf_csc','reference_nmf_csc','direct')
    direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed' and not direct['failures']
    run('compare_nmf_random_state','reference_nmf_random_state','retained_streams')
    streams=json.loads((OUT/'retained_streams.json').read_bytes());assert not streams['failures']
    run('compare_nmf_sparse','reference_nmf_sparse_driver','retained_sparse')
    sparse=json.loads((OUT/'retained_sparse.json').read_bytes());assert not sparse['failures']
    run('compare_nmf_cd','reference_nmf_cd_driver','retained_cd')
    cd=json.loads((OUT/'retained_cd.json').read_bytes())
    run('check_nmf_csc_memory','test_nmf_csc','memory')
    memory=json.loads((OUT/'memory.json').read_bytes());assert memory['passed']
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-nmf-csc-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    loose_bytes=0
    for name in ['retained_sparse.in','retained_sparse.out']:
        p=OUT/name
        if p.exists():
            assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            loose_bytes+=p.stat().st_size;p.unlink()
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,
                direct={k:direct[k] for k in ['configurations','accepted','matching_rejections','fits','groups','max_absolute_errors','versions']},
                retained=dict(stream_configs=streams['configurations'],stream_fits=streams['fits'],sparse_cases=sparse['configurations'],cd_fixtures=cd['fixtures'],
                              cd_rejections=len(cd['rejections']),cd_roundoff_certificates=len(cd['roundoff_stopping_certificates'])),
                memory=memory,preserved_numerics=dict(baseline='d541a2b4',modules=preserved),inputs=frozen,
                cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose_bytes),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CSC NMF PASS; owned build removed',flush=True)

if __name__=='__main__':main()
