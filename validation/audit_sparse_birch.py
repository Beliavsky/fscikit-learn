"""Audit frozen paired CSR BIRCH profiles and exact reference fixture coverage."""
import argparse,hashlib,itertools,json
from collections import Counter
from pathlib import Path
from check_sparse_birch_profiles import PROGRAMS
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('reports',nargs=2,type=Path)
    ap.add_argument('--report',type=Path);args=ap.parse_args();profiles=[];summary={}
    keys=['seed','p','case','layout','query']
    expected=Counter((s,p,c,l,q) for s,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]
                     for c,l,q in itertools.product(range(17),[1,2,3],[0,1]))
    for path in args.reports:
        data=json.loads(path.read_text());assert data['verification_complete']
        assert data['scope']==['sklearn_cluster','sklearn']
        assert [n['program'] for n in data['native']]==PROGRAMS
        assert all(n['passed'] for n in data['native'])
        assert data['facade_verified'] and data['example_verified']
        for p,d in data['inputs_sha256'].items():assert sha(ROOT/p)==d,p
        for group in ['source_sha256','dependency_modules_sha256']:
            for p,d in data[group].items():assert sha(p)==d,p
        assert set(data['comparisons'])=={'sparse','dense','invalid','memory'}
        for item in data['comparisons'].values():assert sha(item['report'])==item['sha256']
        reports={k:json.loads(Path(v['report']).read_text()) for k,v in data['comparisons'].items()}
        sparse=reports['sparse'];assert sparse['verification_complete']
        assert (sparse['fixtures'],sparse['passed_groups'])==(510,3600)
        assert Counter(tuple(c[k] for k in keys) for c in sparse['inventory'])==expected
        assert len(sparse['checks'])==3600 and all(c['passed'] for c in sparse['checks'])
        assert len(sparse['centroid_permutations'])==510
        assert all(p==list(range(len(p))) for p in sparse['centroid_permutations'])
        for p,d in sparse['source_sha256'].items():assert sha(p)==d,p
        invalid=reports['invalid'];assert invalid['verification_complete'] and len(invalid['checks'])==12
        assert all(c['passed'] for c in invalid['checks'])
        assert [c['case'] for c in invalid['checks'] if c['native_subset']]==['changed_controls']
        assert sum(bool(c['source_error']) for c in invalid['checks'])==11
        memory=reports['memory'];assert memory['verification_complete']
        assert memory['rows']==memory['features']==20000 and memory['dense_equivalent_bytes']==3200000000
        assert 0<memory['peak_working_set_bytes']<128*1024**2
        dense=reports['dense'];assert len(dense['checks'])==237 and all(c['passed'] for c in dense['checks'])
        summary[data['profile']]=dict(fixtures=510,groups=3600,dense_groups=237,memory_peak_bytes=memory['peak_working_set_bytes'])
        profiles.append(data)
    assert {p['profile'] for p in profiles}=={'checked','optimized'}
    for key in ['inputs_sha256','source_sha256','archive_sha256','compiler_sha256','shim_sha256']:
        assert profiles[0][key]==profiles[1][key],key
    if args.report:args.report.write_text(json.dumps(dict(verified=True,profiles=summary,native_programs=PROGRAMS,reports_sha256={str(p):sha(p) for p in args.reports}),indent=2)+'\n')
    print('Frozen paired CSR BIRCH profiles and 510-case inventory PASS')
if __name__=='__main__':main()
