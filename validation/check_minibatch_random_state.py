"""CSC NMF integration, strict storage/stage comparisons and safe owned cleanup."""
from pathlib import Path
import json,os,shutil,stat,subprocess,sys,tempfile
import build_minibatch_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    preserved={}
    for name in ['sklearn_decomposition','sklearn_nmf_mu','sklearn_nmf_sparse_data','sklearn_nmf_reconstruction',
                 'sklearn_randomized_svd_core','sklearn_legacy_rng','sklearn_csc']:
        prior=subprocess.run(['git','show','44386883:src/'+name+'.f90'],cwd=ROOT,capture_output=True,check=True).stdout
        assert prior.replace(b'\r\n',b'\n')==(ROOT/'src'/(name+'.f90')).read_bytes().replace(b'\r\n',b'\n'),name
        preserved[name]=sha(ROOT/'src'/(name+'.f90'))
    prior=subprocess.run(['git','show','44386883:src/sklearn_minibatch_nmf.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
    current=(ROOT/'src/sklearn_minibatch_nmf.f90').read_text()
    def initializer(s):return s[s.index('  subroutine initialize('):s.index('  subroutine regularization(')]
    assert initializer(prior)==initializer(current)
    scripts=['check_minibatch_random_state','compare_minibatch_random_state','check_minibatch_csc','compare_minibatch_csc','compare_minibatch_sparse','compare_minibatch_nmf',
             'compare_nmf_random_state','compare_nmf_csc','check_minibatch_csc_memory','check_minibatch_sparse_memory']
    frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
    env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
    def run(script,exe,name,extra=()):
        with (OUT/(name+'.log')).open('w') as log:
            process=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),
                                    '--report',str(OUT/(name+'.json')),*extra],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert process.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-4000:])
        print(name,'PASS',flush=True)
        return json.loads((OUT/(name+'.json')).read_bytes())
    guard=subprocess.run([str(bins['test_minibatch_random_state']),'negative_seed'],cwd=ROOT,env=env,text=True,capture_output=True)
    assert guard.returncode==1 and 'MiniBatchNMF seed must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
    direct=run('compare_minibatch_random_state','reference_minibatch_random_state','direct')
    csc=run('compare_minibatch_csc','reference_minibatch_csc','retained_csc')
    sparse=run('compare_minibatch_sparse','reference_minibatch_sparse_driver','retained_sparse',['--boundary-cases'])
    dense=run('compare_minibatch_nmf','reference_minibatch_nmf_driver','retained_dense',['--results-dir',str(OUT)])
    streams=run('compare_nmf_random_state','reference_nmf_random_state','retained_streams')
    memory=run('check_minibatch_csc_memory','test_minibatch_csc','memory')
    assert memory['passed']
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-minibatch-streams-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    loose_bytes=0
    for name in ['direct.in','direct.out','retained_csc.in','retained_csc.out','retained_sparse.in','retained_sparse.out','minibatch_nmf_input.txt','minibatch_nmf_output.txt']:
        p=OUT/name
        if p.exists():
            assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
            loose_bytes+=p.stat().st_size;p.unlink()
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,
                direct={k:direct[k] for k in ['configurations','accepted','matching_rejections','groups','max_absolute_errors','roundoff_certificates']},
                retained=dict(stream_configs=streams['configurations'],stream_fits=streams['fits'],sparse_cases=sparse['configurations'],dense_groups=len(dense['checks']),csc_configurations=csc['configurations']),
                memory=memory,preserved_numerics=dict(baseline='44386883',modules=preserved,initializer_unchanged=True),inputs=frozen,
                cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose_bytes),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('MiniBatchNMF shared streams PASS; owned build removed',flush=True)

if __name__=='__main__':main()
