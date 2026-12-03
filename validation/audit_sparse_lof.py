"""Audit paired LOF integration evidence, exact fixture inventories and frozen inputs."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
from compare_sparse_lof import fixtures
from check_sparse_lof_profiles import MODULES,PROGRAMS,GUARDS,SUITES,ROOT
from check_sparse_lof_invalid import GUARDS as LOF_GUARDS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True,type=Path);args=ap.parse_args()
    parents=[];reports=[]
    expected=Counter(tuple(sorted(cfg.items())) for seed in [0,7,42,2026,314159] for _,_,cfg in fixtures(seed))
    for profile in ['checked','optimized']:
        path=Path(str(args.prefix)+'_'+profile+'.json');parent=json.loads(path.read_text());parents.append(parent)
        assert parent['verification_complete'] and parent['profile']==profile and parent['rebuilt_scope']==MODULES
        assert parent['optimized_scope']==(MODULES if profile=='optimized' else [])
        assert len(parent['native'])==len(PROGRAMS) and {n['program'] for n in parent['native']}==set(PROGRAMS)
        assert all(n['passed'] for n in parent['native']) and parent['facade_verified']
        assert len(parent['sparse_guards'])==len(GUARDS) and all(c['passed'] for c in parent['sparse_guards'])
        assert all(sha(ROOT/n)==d for n,d in parent['inputs_sha256'].items())
        assert all(sha(n)==d for n,d in parent['source_sha256'].items())
        assert all(sha(n)==d for n,d in parent['dependency_modules_sha256'].items())
        assert set(parent['comparisons'])=={s[0] for s in SUITES}
        summaries={}
        for key,record in parent['comparisons'].items():
            assert sha(record['report'])==record['sha256']
            report=json.loads(Path(record['report']).read_text())
            if key=='lof':
                assert report['verification_complete'] and not report['differences']
                assert Counter(tuple(sorted(c.items())) for c in report['inventory'])==expected
                assert report['fixtures']==sum(expected.values())
                assert report['passed_groups']==sum(9 if dict(cfg)['novelty'] else 6 for cfg,count in expected.items() for _ in range(count))
                assert all(sha(n)==d for n,d in report['source_sha256'].items())
                summaries[key]=dict(fixtures=report['fixtures'],groups=report['passed_groups'])
            elif key=='lof_invalid':
                assert report['verification_complete'] and len(report['checks'])==len(LOF_GUARDS)
                assert {c['case'] for c in report['checks']}==set(LOF_GUARDS)
                assert all(c['passed'] and c['source_error'] for c in report['checks'])
                summaries[key]=dict(checks=len(report['checks']))
            elif key=='fitted_graphs':
                assert report['verification_complete'] and report['fixtures']==1350 and report['passed_groups']==4050 and not report['differences']
                summaries[key]=dict(fixtures=1350,groups=4050)
            elif key=='graphs':
                assert report['strict_parity'] and not report['differences']
                assert report['configurations']==3972 and report['groups']==26478
                summaries[key]=dict(fixtures=report['configurations'],groups=report['groups'])
            else:
                expected_counts={'sparse':(2735,6420,1130),'supervised':(1300,3780,240),'radius':(15400,59162,4700),'transformers':(7720,39120,1200)}
                count,groups,rejections=expected_counts[key]
                assert report['verification_complete'] and report['fixtures']==count
                assert len(report['checks'])==groups and len(report['source_rejections'])==rejections
                assert all(c['passed'] for c in report['checks'])
                summaries[key]=dict(fixtures=count,groups=groups,source_rejections=rejections)
        reports.append(dict(report_sha256=sha(path),suites=summaries))
    assert parents[0]['inputs_sha256']==parents[1]['inputs_sha256']
    assert parents[0]['archive_sha256']==parents[1]['archive_sha256']
    assert reports[0]['suites']==reports[1]['suites']
    result=dict(verified=True,profiles=dict(zip(['checked','optimized'],reports)),rebuilt_modules=len(MODULES),native_programs=len(PROGRAMS),inputs=len(parents[0]['inputs_sha256']))
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Paired LOF audits PASS:',result['rebuilt_modules'],'modules;',result['native_programs'],'native programs')


if __name__=='__main__':main()
