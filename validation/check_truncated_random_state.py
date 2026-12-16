"""TruncatedSVD borrowed streams, retained numerical audits and owned cleanup."""
from pathlib import Path
import hashlib,json,os,re,shutil,stat,subprocess,sys,tempfile
import build_truncated_random_state as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
    package=json.loads((OUT/'package_report.json').read_bytes())
    assert package['status']=='passed' and package['tests']==cfg.TESTS
    assert all(sha(p)==h for p,h in package['inputs'].items())
    bins={Path(p).stem:Path(p) for p in package['binaries']}
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    preserved={}
    for name in ['sklearn_pca','sklearn_nca','sklearn_randomized_svd_core','sklearn_sparse_moments','sklearn_csc']:
        prior=subprocess.run(['git','show','191c8144:src/'+name+'.f90'],cwd=ROOT,capture_output=True,check=True).stdout
        current=(ROOT/'src'/(name+'.f90')).read_bytes()
        assert prior.replace(b'\r\n',b'\n')==current.replace(b'\r\n',b'\n'),name
        preserved[name]=sha(ROOT/'src'/(name+'.f90'))
    scripts=['check_truncated_random_state','compare_truncated_random_state','compare_truncated_sparse',
             'compare_truncated_arpack','compare_truncated_raw_statistics','compare_pca_random_state',
             'compare_gp_kernels','compare_function_transformer','compare_pca_sparse']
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
    run('compare_truncated_random_state','reference_truncated_random_state',['--report',OUT/'direct.json'],'direct')
    direct=json.loads((OUT/'direct.json').read_bytes());assert direct['status']=='passed' and not direct['failures']
    run('compare_truncated_sparse','reference_truncated_sparse_driver',['--report',OUT/'randomized.json'],'randomized')
    randomized=json.loads((OUT/'randomized.json').read_bytes())
    assert all(c['passed'] for c in randomized['checks'])
    invalid=json.loads((OUT/'randomized_invalid.json').read_bytes());assert all(c['passed'] for c in invalid['checks'])
    run('compare_truncated_arpack','reference_truncated_arpack_driver',
        ['--report',OUT/'arpack.json','--allow-undefined-ratios'],'arpack')
    arpack=json.loads((OUT/'arpack.json').read_bytes());assert not arpack['failures']
    assert arpack['numerical_certificates']==2
    run('compare_truncated_raw_statistics','reference_truncated_raw_statistics_driver',
        ['--report',OUT/'raw_statistics.json'],'raw_statistics')
    raw=json.loads((OUT/'raw_statistics.json').read_bytes());assert raw['status']=='passed' and not raw['failures']
    run('compare_pca_random_state','reference_pca_random_state',['--report',OUT/'pca_streams.json'],'pca_streams')
    pca=json.loads((OUT/'pca_streams.json').read_bytes());assert not pca['failures']
    assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
    assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
    work=Path(package['workspace']).absolute()
    assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-truncated-random-state-')
    count=total=0
    for base,dirs,files in os.walk(work):
        for name in dirs+files:
            p=Path(base)/name;info=p.lstat()
            assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
            if p.is_file():count+=1;total+=info.st_size
    shutil.rmtree(work)
    # Remove only the passing raw-statistics verifier's owned loose case artifacts.
    loose=list(OUT.glob('raw_statistics_case_*'));loose_bytes=0;digest=hashlib.sha256()
    for p in sorted(loose):
        assert re.fullmatch(r'raw_statistics_case_\d+\.(in|out|stderr|expected\.json)',p.name),p
        assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
        assert p.is_file()
        data=p.read_bytes();loose_bytes+=len(data);digest.update(p.name.encode()+b'\0'+data)
    for p in loose:p.unlink()
    report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,
                preserved_numerics=dict(baseline='191c8144',modules=preserved),
                direct={k:direct[k] for k in ['configurations','fits','groups','max_absolute_errors','versions']},source_QR_constraint_bypasses=len(direct['source_constraint_bypasses']),
                retained=dict(randomized_fixtures=randomized['fixtures'],randomized_groups=len(randomized['checks']),
                              rejections=len(invalid['checks']),arpack_cases=arpack['configurations'],
                              arpack_undefined_ratio_certificates=arpack['numerical_certificates'],
                              raw_statistics_cases=raw['configurations'],pca_stream_configs=pca['configurations'],pca_stream_fits=pca['fits']),
                inputs=frozen,cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,
                                          loose_files=len(loose),loose_bytes=loose_bytes,loose_sha256=digest.hexdigest()),
                evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('TruncatedSVD shared streams PASS; owned build and loose case artifacts removed',flush=True)

if __name__=='__main__':main()
