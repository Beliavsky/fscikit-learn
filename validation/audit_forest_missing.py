"""Verify cold/warm missing-forest inventories, immutable inputs and retained evidence."""
from pathlib import Path
import argparse,hashlib,json
from compare_forest_missing import cold_fixtures,warm_fixtures
from check_forest_missing_profiles import TESTS
from check_forest_missing_invalid import ACTIONS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();profiles=[];retained={}
    for name in ['checked','optimized']:
        path=a.directory/(name+'.json');r=json.loads(path.read_text())
        assert r['verification_complete'] and r['profile']==name
        assert [v['program'] for v in r['native']]==TESTS and len(TESTS)==33
        assert all(v['passed'] for v in r['native'])
        for key,v in r['evidence'].items():assert sha(v['report'])==v['sha256'],key
        for kind in ['classification','regression']:
            for warm in [False,True]:
                key=('warm_' if warm else 'cold_')+kind
                data=json.loads(Path(r['evidence'][key]['report']).read_text())
                expected=[c for c,*_ in (warm_fixtures(kind) if warm else cold_fixtures(kind))]
                assert data['configurations']==(192 if warm else 576)
                assert data['native_returncode']==0 and data['failed_configurations']==0
                assert [v['case'] for v in data['records']]==expected
                assert all(not v['differences'] for v in data['records'])
                if warm:assert data['sequences']==48
                for p,digest in data['missing_source_sha256'].items():assert sha(p)==digest,p
        guard=json.loads(Path(r['evidence']['forest_guards']['report']).read_text())
        assert guard['verification_complete'] and len(ACTIONS)==12
        assert [v['action'] for v in guard['checks']]==ACTIONS and all(v['passed'] for v in guard['checks'])
        for key in ['missing','guards','joint_regression','joint_classification','criteria','pruning',
                    'forest_regression','forest_classification']:
            data=json.loads(Path(r['evidence'][key]['report']).read_text())
            assert data.get('verification_complete',True) and not data.get('failed_configurations',0)
            assert not data.get('failures',[])
            count=data.get('fixtures',data.get('configurations'))
            if isinstance(count,list):count=len(count)
            retained[name+'_'+key]=count
        for p,digest in r['inputs_sha256'].items():assert sha(p)==digest,p
        profiles.append(r)
    assert profiles[0]['inputs_sha256']==profiles[1]['inputs_sha256']
    a.report.write_text(json.dumps(dict(verified=True,cold_fixtures=1152,warm_stages=384,warm_sequences=96,
        guards=12,native_programs=33,retained=retained,
        profiles={name:sha(a.directory/(name+'.json')) for name in ['checked','optimized']},
        audit_sha256=sha(__file__)),indent=2)+'\n')
    print('Missing-forest cold/warm inventory and integration audit PASS',flush=True)

if __name__=='__main__':main()
