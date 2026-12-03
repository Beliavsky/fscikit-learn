"""Audit paired sparse MiniBatchKMeans, seeding and retained clustering evidence."""
import argparse,hashlib,itertools,json
from pathlib import Path
from collections import Counter
from check_sparse_minibatch_profiles import ROOT,MODULES,PROGRAMS
from compare_sparse_minibatch_kmeans import cases
from check_sparse_minibatch_invalid import GUARDS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prefix',type=Path,required=True);args=ap.parse_args();parents=[];profiles={}
    expected=Counter()
    for seed,n,p in [(0,301,2),(7,65,3),(42,88,4),(2026,49,5),(314159,81,17)]:
        for x,w,options,op,chunk,initial,case in cases(seed,n,p):
            for layout,query in itertools.product([1,2,3],[0,1]):
                expected[tuple(sorted(dict(seed=seed,n=x.shape[0],p=x.shape[1],case=case,layout=layout,fit_storage=2 if op in [5,6] else 3 if case==19 else 1,query_storage=query).items()))]+=1
    for profile in ['checked','optimized']:
        path=Path(str(args.prefix)+'_'+profile+'.json');parent=json.loads(path.read_text());parents.append(parent)
        assert parent['verification_complete'] and parent['scope']==MODULES and len(MODULES)==7
        assert {n['program'] for n in parent['native']}==set(PROGRAMS) and all(n['passed'] for n in parent['native'])
        assert parent['facade_verified'] and parent['example_verified']
        assert all(sha(ROOT/p)==d for p,d in parent['inputs_sha256'].items())
        assert all(sha(p)==d for p,d in parent['source_sha256'].items()) and all(sha(p)==d for p,d in parent['dependency_modules_sha256'].items())
        reports={}
        for key,entry in parent['comparisons'].items():
            assert sha(entry['report'])==entry['sha256'];reports[key]=json.loads(Path(entry['report']).read_text())
        assert set(reports)=={'sparse','invalid','memory','seeding','weighted','dense','bicluster'}
        sparse=reports['sparse'];assert sparse['verification_complete'] and not sparse['differences'] and sparse['fixtures']==1110
        assert Counter(tuple(sorted(c.items())) for c in sparse['inventory'])==expected
        assert all(sha(p)==d for p,d in sparse['source_sha256'].items()) and all(sha(p)==d for p,d in sparse['inputs_sha256'].items())
        invalid=reports['invalid'];assert invalid['verification_complete'] and {c['case'] for c in invalid['checks']}==set(GUARDS)
        assert all(c['passed'] and c['source_error'] for c in invalid['checks'])
        memory=reports['memory'];assert memory['verification_complete'] and memory['rows']==50000 and memory['features']==20000
        assert memory['dense_equivalent_bytes']==8000000000 and memory['peak_working_set_bytes']<128*1024**2
        for key,seeds,count in [('dense',[0,7,42,2026],34),('bicluster',[0,7,42,2026],20)]:
            checks=reports[key]['checks'];assert all(c['passed'] for c in checks)
            assert {(c['seed'],c['case']) for c in checks}==set(itertools.product(seeds,range(count)))
            assert len({(c['seed'],c['case'],c['name']) for c in checks})==len(checks)
        seeding=reports['seeding'];assert all(c['passed'] for c in seeding['checks']) and all(c['passed'] for c in seeding['rejections'])
        assert all(sha(p)==d for p,d in seeding['hashes'].items() if Path(p).exists())
        weighted=reports['weighted'];assert weighted['groups']==7*weighted['configurations']
        profiles[profile]=dict(report_sha256=sha(path),fixtures=sparse['fixtures'],groups=sparse['passed_groups'],input_rejections=len(invalid['checks']),memory_peak_bytes=memory['peak_working_set_bytes'],seeding_fixtures=seeding['fixtures'],seeding_groups=len(seeding['checks']),seeding_rejections=len(seeding['rejections']),seeding_certificates=len(seeding['identical_distance_certificates']),weighted_fixtures=weighted['configurations'],weighted_groups=weighted['groups'],dense_groups=len(reports['dense']['checks']),bicluster_groups=len(reports['bicluster']['checks']))
    assert parents[0]['inputs_sha256']==parents[1]['inputs_sha256'] and parents[0]['archive_sha256']==parents[1]['archive_sha256']
    a,b=[{k:v for k,v in p.items() if k not in ['report_sha256','memory_peak_bytes']} for p in profiles.values()];assert a==b
    result=dict(verified=True,modules=MODULES,native_programs=PROGRAMS,profiles=profiles,frozen_inputs=len(parents[0]['inputs_sha256']))
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result,indent=2)+'\n');print('Paired CSR MiniBatchKMeans audits PASS')


if __name__=='__main__':main()
