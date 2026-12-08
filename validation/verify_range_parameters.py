"""Audit the rebuilt parameter ABI, range comparisons and controlled cleanup."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'validation'))
from verify_svr_composition import stored


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    out=ROOT/'validation/results/range_parameters'
    if a.after_cleanup:
        v=read(out/'verification.json');c=read(out/'cleanup.json');assert c['complete']
        assert sha(out/'verification_before_cleanup.json')==c['pre_verification_sha256']
        assert {r['path'] for r in c['executables']}==set(v['executables'])
        for r in c['executables']:assert r==v['executables'][r['path']] and not Path(r['path']).exists()
        for p,d in v['retained_sha256'].items():assert sha(p)==d,p
        assert c['stored_bytes_recovered']==sum(r['stored_bytes'] for r in c['executables'])
        v['after_cleanup']=True;(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
        print('Range parameter post-cleanup PASS');return
    package=read(out/'package.json');assert package['passed']
    owned=[Path(package['workspace']).resolve(),*[Path((out/p).read_text().strip()).resolve() for p in ['workspace.txt','final_workspace.txt']]]
    retained={};executables={};summary={}
    def artifact(p,d):
        p=str(Path(p).resolve());assert sha(p)==d,p
        if Path(p).suffix=='.exe' and any(Path(p).is_relative_to(folder) for folder in owned):
            executables[p]=dict(path=p,sha256=d,bytes=Path(p).stat().st_size,stored_bytes=stored(p))
        else:retained[p]=d
    for p,d in package['inputs_sha256'].items():artifact(p,d)
    assert len(package['artifacts'])==293
    for p,v in package['artifacts'].items():artifact(p,v['sha256']);artifact(v['copy'],v['sha256'])
    for p,v in package['binaries'].items():artifact(p,v['sha256'])
    artifact(out/'package.log',package['log_sha256'])
    artifact(Path(package['workspace'])/'fpm.toml',package['manifest_sha256'])
    artifact(Path(package['workspace'])/'app/main.f90',package['consumer_sha256'])
    terminal=read(out/'terminal.json');assert len(terminal)==2 and all(v['returncode']==0 for v in terminal)
    oracle=read(out/'reference_oracles.json');assert oracle['versions']['sklearn']=='1.6.1' and len(oracle['records'])==480
    for p,d in oracle['inputs_sha256'].items():artifact(p,d)
    for name in ['checked','optimized']:
        data=read(out/(name+'.json'));assert data['status']=='complete'
        assert len(data['native'])==8 and all(v['returncode']==0 for v in data['native'])
        assert len(data['guards'])==4 and all(v['returncode'] and v['expected'] in v['stdout'] for v in data['guards'])
        for p,d in {**data['inputs_sha256'],**data['objects']}.items():artifact(p,d)
        for v in data['binaries'].values():artifact(v['path'],v['sha256'])
        entry=data['comparison'];artifact(entry['path'],entry['sha256']);report=read(entry['path'])
        assert report['passed'] and not report['failures'] and report['configurations']==480 and report['groups']==4800
        for p,d in report['inputs_sha256'].items():artifact(p,d)
        maximum=0.
        for row,ref in zip(report['records'],oracle['records']):
            assert row['case']==ref['case'] and row['passed'] and len(row['checks'])==10
            for check,want in zip(row['checks'],ref['expected']):
                assert check['passed'] and check['expected']==want
                maximum=max(maximum,max(abs(x-y) for x,y in zip(check['actual'],want)))
        entry=data['legacy'];artifact(entry['path'],entry['sha256']);legacy=read(entry['path'])
        assert legacy['checks'] and all(v['passed'] for v in legacy['checks'])
        artifact(data['binaries']['reference_parameter_space_driver']['path'],legacy['native_sha256'])
        artifact(ROOT/'validation/compare_parameter_space.py',legacy['validator_sha256'])
        import sklearn
        for p,d in legacy['source_sha256'].items():artifact(Path(sklearn.__file__).parent/p,d)
        folder=Path(data['binaries']['reference_parameter_space_driver']['path']).parent
        for module in ['sklearn_parameter_space','sklearn_search_adapters']:
            assert sha(folder/(module+'.mod'))==sha(out/'deps_fresh'/(module+'.mod'))
        summary[name]=dict(configurations=480,groups=4800,native=8,guards=4,legacy_fixtures=legacy['fixtures'],legacy_groups=len(legacy['checks']),max_absolute_source_error=maximum)
    diagnostic=read(out/'diagnostic.json');assert diagnostic['passed'] and diagnostic['configurations']==480
    for p,d in diagnostic['inputs_sha256'].items():artifact(p,d)
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],capture_output=True,text=True,check=True).stdout.splitlines():
        if path in ['src/sklearn_parameter_space.f90','src/sklearn_search_adapters.f90']:continue
        old=subprocess.run(['git','show','1d3230f:'+path],capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==288
    artifact(__file__,sha(__file__))
    for p in out.rglob('*'):
        if p.is_file() and p.name not in ['verification.json','cleanup.json']:retained[str(p.resolve())]=sha(p)
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,baseline='1d3230f',profiles=summary,
          snapshot_files=293,actual_package_interfaces=True,unchanged_native=unchanged,executables=executables,retained_sha256=retained),indent=2)+'\n')
    print('Range parameter audit PASS',summary,'executables',len(executables))


if __name__=='__main__':main()
