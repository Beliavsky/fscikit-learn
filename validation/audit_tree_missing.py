"""Audit the complete missing-training fixture inventory and frozen integration evidence."""
from pathlib import Path
import argparse,hashlib,json
from compare_tree_missing import fixtures
from check_tree_missing_profiles import TESTS
from check_tree_missing_invalid import ACTIONS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    expected=[c for c,*_ in fixtures()];profiles=[];details={}
    for name in ['checked','optimized']:
        path=a.directory/(name+'.json');r=json.loads(path.read_text())
        assert r['verification_complete'] and r['profile']==name
        assert [v['program'] for v in r['native']]==TESTS and all(v['passed'] for v in r['native'])
        for key,v in r['evidence'].items():assert sha(v['report'])==v['sha256'],key
        missing=json.loads(Path(r['evidence']['missing']['report']).read_text())
        assert missing['verification_complete'] and not missing['failures']
        assert missing['fixtures']==1440 and missing['values']==267768
        assert [v['config'] for v in missing['records']]==expected
        assert all(not v['differences'] for v in missing['records'])
        for p,digest in missing['missing_source_sha256'].items():assert sha(p)==digest,p
        guards=json.loads(Path(r['evidence']['guards']['report']).read_text())
        assert guards['verification_complete'] and [v['action'] for v in guards['checks']]==ACTIONS
        assert len(ACTIONS)==12 and all(v['passed'] for v in guards['checks'])
        for key in ['joint_regression','joint_classification','criteria','pruning']:
            data=json.loads(Path(r['evidence'][key]['report']).read_text())
            assert not data.get('failed_configurations',0)
            details[name+'_'+key]=data.get('configurations',data.get('fixtures'))
        for p,digest in r['inputs_sha256'].items():assert sha(p)==digest,p
        profiles.append(r)
    assert profiles[0]['inputs_sha256']==profiles[1]['inputs_sha256']
    a.report.write_text(json.dumps(dict(verified=True,fixtures=1440,values=267768,guards=12,
        native_programs=len(TESTS),retained=details,
        profiles={name:sha(a.directory/(name+'.json')) for name in ['checked','optimized']},
        audit_sha256=sha(__file__)),indent=2)+'\n')
    print('Missing-data CART/ExtraTree exact-inventory audit PASS',flush=True)

if __name__=='__main__':main()
