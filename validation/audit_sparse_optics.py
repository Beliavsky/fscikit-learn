"""Audit frozen paired CSR OPTICS profiles, source boundaries and retained graphs."""
import argparse,hashlib,itertools,json
from collections import Counter
from pathlib import Path
from check_sparse_optics_profiles import PROGRAMS
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('reports',nargs=2,type=Path)
    ap.add_argument('--report',type=Path);args=ap.parse_args();profiles=[];summary={}
    keys=['seed','p','metric','case','layout'];expected=Counter()
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        for metric,case,layout in itertools.product(['euclidean','manhattan','cosine','precomputed'],range(11),[1,2,3]):
            expected[(seed,p,metric,case,layout)]+=1
        for metric,case,layout in itertools.product(['minkowski'],[8,9,10],[1,2,3]):
            expected[(seed,30,metric,case,layout)]+=1
        for metric,case in [('sqeuclidean',11),('chebyshev',12)]:
            for layout in [1,2,3]:expected[(seed,30,metric,case,layout)]+=1
    for path in args.reports:
        data=json.loads(path.read_text());assert data['verification_complete']
        assert data['scope']==['sklearn_dbscan','sklearn_optics','sklearn_cluster','sklearn']
        assert len(PROGRAMS)==len(set(PROGRAMS))==23
        assert [n['program'] for n in data['native']]==PROGRAMS
        assert all(n['passed'] for n in data['native'])
        assert data['facade_verified'] and data['example_verified'] and data['legacy_guards']==16
        for p,d in data['inputs_sha256'].items():assert sha(ROOT/p)==d,p
        for group in ['source_sha256','dependency_modules_sha256']:
            for p,d in data[group].items():assert sha(p)==d,p
        assert set(data['comparisons'])=={'sparse','dense','graph','invalid','memory'}
        for item in data['comparisons'].values():assert sha(item['report'])==item['sha256']
        reports={k:json.loads(Path(v['report']).read_text()) for k,v in data['comparisons'].items()}
        sparse=reports['sparse'];assert sparse['verification_complete'] and not sparse['differences']
        assert (sparse['fixtures'],sparse['groups'],len(sparse['rejections']))==(615,3945,120)
        inventory=sparse['inventory']+sparse['rejections']
        assert Counter(tuple(c[k] for k in keys) for c in inventory)==expected
        assert all(c['passed'] for c in sparse['rejections'])
        for p,d in sparse['source_sha256'].items():assert sha(p)==d,p
        invalid=reports['invalid'];assert invalid['verification_complete'] and len(invalid['checks'])==13
        assert all(c['passed'] and c['source_error'] for c in invalid['checks'])
        memory=reports['memory'];assert memory['verification_complete']
        assert (memory['rows'],memory['features'],memory['dense_equivalent_bytes'])==(2000,1000000,16000000000)
        assert 0<memory['peak_working_set_bytes']<128*1024**2
        dense=reports['dense'];assert len(dense['checks'])==432 and all(c['passed'] for c in dense['checks'])
        graph=reports['graph'];assert (graph['configurations'],graph['groups'])==(1280,6400)
        assert len(graph['certificates'])==4 and graph['exact_configurations']==1276
        summary[data['profile']]=dict(fixtures=615,groups=3945,rejections=120,dense_groups=432,graph_configurations=1280,graph_groups=6400,graph_certificates=4,memory_peak_bytes=memory['peak_working_set_bytes'])
        profiles.append(data)
    assert {p['profile'] for p in profiles}=={'checked','optimized'}
    for key in ['inputs_sha256','source_sha256','archive_sha256','compiler_sha256','shim_sha256']:
        assert profiles[0][key]==profiles[1][key],key
    if args.report:args.report.write_text(json.dumps(dict(verified=True,profiles=summary,native_programs=PROGRAMS,reports_sha256={str(p):sha(p) for p in args.reports}),indent=2)+'\n')
    print('Frozen paired CSR OPTICS profiles and 735-case inventory PASS')
if __name__=='__main__':main()
