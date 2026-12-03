"""Verify unchecked IsolationForest inputs, components, rejection cases and integration."""
from pathlib import Path
import argparse,hashlib,json
from compare_isolation_missing import fixtures
from check_isolation_missing_profiles import TESTS
from check_isolation_missing_invalid import ACTIONS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();expected=[c for c,*_ in fixtures()];profiles=[]
    for name in ['checked','optimized']:
        r=json.loads((a.directory/(name+'.json')).read_text())
        assert r['verification_complete'] and r['profile']==name
        assert [v['program'] for v in r['native']]==TESTS and len(TESTS)==34
        assert all(v['passed'] for v in r['native'])
        for key,v in r['evidence'].items():assert sha(v['report'])==v['sha256'],key
        data=json.loads(Path(r['evidence']['isolation']['report']).read_text())
        assert data['verification_complete'] and not data['failures']
        assert data['fixtures']==132 and data['groups']==8960 and data['rejections']==4
        assert [v['config'] for v in data['records']]==expected
        assert all(not v['differences'] for v in data['records'])
        for p,digest in data['source_sha256'].items():assert sha(p)==digest,p
        guard=json.loads(Path(r['evidence']['isolation_guards']['report']).read_text())
        assert guard['verification_complete'] and len(ACTIONS)==11
        assert [v['action'] for v in guard['checks']]==ACTIONS and all(v['passed'] for v in guard['checks'])
        legacy=json.loads(Path(r['evidence']['isolation_legacy']['report']).read_text())
        assert len(legacy['checks'])==9060 and all(v['passed'] for v in legacy['checks'])
        for key,v in r['evidence'].items():
            data=json.loads(Path(v['report']).read_text())
            assert not data.get('failed_configurations',0) and data.get('verification_complete',True)
            assert not data.get('failures',[])
        for p,digest in r['inputs_sha256'].items():assert sha(p)==digest,p
        profiles.append(r)
    assert profiles[0]['inputs_sha256']==profiles[1]['inputs_sha256']
    a.report.write_text(json.dumps(dict(verified=True,fixtures=132,successful_fixtures=128,groups=8960,
        paired_feature_rejections=4,guards=11,legacy_groups=9060,native_programs=34,
        profiles={name:sha(a.directory/(name+'.json')) for name in ['checked','optimized']},
        audit_sha256=sha(__file__)),indent=2)+'\n')
    print('Unchecked IsolationForest inventory and integration audit PASS',flush=True)

if __name__=='__main__':main()
