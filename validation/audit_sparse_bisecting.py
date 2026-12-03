"""Audit frozen paired BisectingKMeans profiles and exact fixture coverage."""
import argparse, hashlib, itertools, json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('reports',nargs=2,type=Path)
    args=ap.parse_args();profiles=[]
    keys=['seed','n','p','case','layout','query_storage','refit']
    expected=Counter()
    for seed,n,p in [(0,31,2),(7,27,3),(42,32,4),(2026,25,5),(314159,33,17)]:
        for case in range(22):
            for layout,query,refit in itertools.product([1,2,3],[0,1],[0,1] if case in [0,4,9,11] else [0]):
                expected[(seed,n,p,case,layout,query,refit)]+=1
    for path in args.reports:
        data=json.loads(path.read_text());assert data['verification_complete']
        assert len(data['scope'])==7 and len(data['native'])==13
        assert all(n['passed'] for n in data['native'])
        assert data['facade_verified'] and data['example_verified']
        for p,d in data['inputs_sha256'].items():assert sha(ROOT/p)==d,p
        for group in ['source_sha256','dependency_modules_sha256']:
            for p,d in data[group].items():assert sha(p)==d,p
        for item in data['comparisons'].values():assert sha(item['report'])==item['sha256']
        reports={k:json.loads(Path(v['report']).read_text()) for k,v in data['comparisons'].items()}
        sparse=reports['bisecting'];assert sparse['verification_complete'] and not sparse['differences']
        assert (sparse['fixtures'],sparse['passed_groups'],len(sparse['rejections']))==(760,10730,20)
        inventory=sparse['inventory']+sparse['rejections']
        assert Counter(tuple(c[k] for k in keys) for c in inventory)==expected
        assert all(c['passed'] for c in sparse['rejections'])
        invalid=reports['bisecting_invalid'];assert invalid['verification_complete'] and len(invalid['checks'])==14
        assert all(c['passed'] for c in invalid['checks'])
        memory=reports['bisecting_memory'];assert memory['verification_complete']
        assert memory['peak_working_set_bytes']<128*1024**2
        for key in ['dense','bicluster','bisecting_dense']:
            assert reports[key]['checks'] and all(c['passed'] for c in reports[key]['checks'])
        assert len(reports['dense']['checks'])==2440
        assert len(reports['bicluster']['checks'])==2992
        assert len(reports['bisecting_dense']['checks'])==1152
        for key in ['sparse','invalid','memory']:
            assert reports[key]['verification_complete'],key
        assert (reports['sparse']['fixtures'],reports['sparse']['passed_groups'])==(1110,20832)
        seeding=reports['seeding'];assert seeding['fixtures']==2407
        assert len(seeding['checks'])==9628 and all(c['passed'] for c in seeding['checks'])
        assert len(seeding['rejections'])==40 and len(seeding['identical_distance_certificates'])==8
        weighted=reports['weighted'];assert weighted['configurations']==9324 and weighted['groups']==65268
        assert len(weighted['configuration_inventory'])==9324
        assert weighted['max_scaled_error']<=6e-8
        profiles.append(data)
    assert {p['profile'] for p in profiles}=={'checked','optimized'}
    for key in ['inputs_sha256','source_sha256','archive_sha256','compiler_sha256','shim_sha256']:
        assert profiles[0][key]==profiles[1][key],key
    print('Frozen paired CSR BisectingKMeans profiles and 780-case inventory PASS')

if __name__=='__main__':main()
