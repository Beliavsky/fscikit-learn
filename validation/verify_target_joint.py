"""Audit the joint target dispatch, reference comparisons and controlled cleanup."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'validation'))
from verify_svr_composition import stored


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    out=ROOT/'validation/results/target_joint'
    if a.after_cleanup:
        v=read(out/'verification.json');c=read(out/'cleanup.json');assert c['complete']
        assert sha(out/'verification_before_cleanup.json')==c['pre_verification_sha256']
        assert {r['path'] for r in c['executables']}==set(v['executables'])
        for r in c['executables']:assert r==v['executables'][r['path']] and not Path(r['path']).exists()
        for p,d in v['retained_sha256'].items():assert sha(p)==d,p
        assert c['stored_bytes_recovered']==sum(r['stored_bytes'] for r in c['executables'])
        v['after_cleanup']=True;(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
        print('Joint target post-cleanup PASS');return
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
        assert len(data['native'])==10 and all(v['returncode']==0 for v in data['native'])
        assert len(data['guards'])==3 and all(v['returncode'] and v['expected'] in v['stdout'] for v in data['guards'])
        for p,d in {**data['inputs_sha256'],**data['objects']}.items():artifact(p,d)
        for v in data['binaries'].values():artifact(v['path'],v['sha256'])
        entry=data['comparison'];artifact(entry['path'],entry['sha256']);report=read(entry['path'])
        assert report['passed'] and not report['failures'] and report['configurations']==480 and report['groups']==1752 and report['accepted']==292 and report['rejected']==188
        for p,d in report['inputs_sha256'].items():artifact(p,d)
        maximum=0.
        for row,ref in zip(report['records'],oracle['records']):
            assert row['case']==ref['case'] and row['passed'] and len(row['checks'])==(0 if ref['exception'] else 6)
            for check,want in zip(row['checks'],ref['expected']):
                assert check['passed'] and check['expected']==want
                maximum=max(maximum,max(abs(x-y) for x,y in zip(check['actual'],want)))
        entry=data['memory'];artifact(entry['path'],entry['sha256']);memory=read(entry['path'])
        assert memory['passed'] and memory['dense_design_bytes']==20000000000
        folder=Path(data['binaries']['reference_target_joint_driver']['path']).parent
        for module in ['sklearn_matrix_regression','sklearn_compose','sklearn']:
            assert sha(folder/(module+'.mod'))==sha(out/'deps_fresh'/(module+'.mod'))
        summary[name]=dict(configurations=480,accepted=292,rejected=188,groups=1752,native=10,guards=3,
                           max_absolute_source_error=maximum,peak_working_set_bytes=memory['peak_working_set_bytes'])
    diagnostic=read(out/'diagnostic_final.json');assert diagnostic['passed'] and diagnostic['configurations']==480
    for p,d in diagnostic['inputs_sha256'].items():artifact(p,d)
    first=read(out/'reference_oracles_initial.json');correction=read(out/'oracle_backend_correction.json')
    assert sha(out/'reference_oracles_initial.json')==correction['before_sha256']
    assert sha(out/'reference_oracles.json')==correction['after_sha256']
    assert sha(out/'initial_compare_target_joint.py')==correction['old_helper_sha256']
    assert sha(ROOT/'validation/compare_target_joint.py')==correction['new_helper_sha256']
    assert correction['recomputed_cases']==48
    assert len(first['records'])==len(oracle['records'])==480
    for a,b in zip(first['records'],oracle['records']):
        assert a['case']==b['case']
        if a['case']['kind']!=10:assert a==b
    for p,d in first['inputs_sha256'].items():
        proxy=out/'initial_compare_target_joint.py' if Path(p)==ROOT/'validation/compare_target_joint.py' else p
        artifact(proxy,d)
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],capture_output=True,text=True,check=True).stdout.splitlines():
        if path in ['src/sklearn_matrix_regression.f90','src/sklearn_compose.f90']:continue
        old=subprocess.run(['git','show','63a795e:'+path],capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==288
    artifact(__file__,sha(__file__))
    for p in out.rglob('*'):
        if p.is_file() and p.name not in ['verification.json','cleanup.json']:retained[str(p.resolve())]=sha(p)
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,baseline='63a795e',profiles=summary,
          snapshot_files=293,actual_package_interfaces=True,unchanged_native=unchanged,executables=executables,retained_sha256=retained),indent=2)+'\n')
    print('Joint target audit PASS',summary,'executables',len(executables))


if __name__=='__main__':main()
