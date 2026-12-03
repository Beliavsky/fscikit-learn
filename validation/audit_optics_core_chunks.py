"""Audit frozen OPTICS core batches, exact budgets, graph outputs and memory limits."""
import argparse,hashlib,itertools,json
from collections import Counter
from pathlib import Path
import numpy as np
from check_optics_core_chunks_profiles import PROGRAMS
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('reports',nargs=2,type=Path);ap.add_argument('--report',type=Path);args=ap.parse_args();profiles=[];summary={}
    keys=['seed','p','metric','case','layout','budget','working_memory'];expected=Counter()
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        for metric in ['euclidean','manhattan','cosine','precomputed']:
            for case,layout in itertools.product([0,1,2,3,4,13,14],[1,2,3] if metric=='precomputed' else [1,2,3,4]):
                k=4 if case==1 else 24 if case in [13,14] else 3
                for tag,memory in [('zero',0.),('two_rows',32.*k/1048576.),('full',1024.)]:expected[(seed,p,metric,case,layout,tag,memory)]+=1
    for rows in [1,2,3,5,23,24]:
        center=48.*rows/1048576.
        for tag,memory in [(f'row_{rows}_below',float(np.nextafter(center,0.))),(f'row_{rows}_exact',center),(f'row_{rows}_above',float(np.nextafter(center,np.inf)))]:expected[(0,2,'euclidean',0,1,tag,memory)]+=1
    expected[(0,2,'euclidean',0,1,'negative',-.25)]+=1
    assert sum(expected.values())==1594
    for path in args.reports:
        d=json.loads(path.read_text());assert d['verification_complete']
        assert d['scope']==['sklearn_optics','sklearn_cluster','sklearn']
        assert len(PROGRAMS)==len(set(PROGRAMS))==24 and [p['program'] for p in d['native']]==PROGRAMS
        assert all(p['passed'] for p in d['native']) and d['facade_verified'] and d['example_verified'] and d['legacy_guards']==16
        for p,v in d['inputs_sha256'].items():assert sha(ROOT/p)==v,p
        for group in ['source_sha256','dependency_modules_sha256']:
            for p,v in d[group].items():assert sha(p)==v,p
        assert set(d['comparisons'])=={'chunks','budget_invalid','core_memory','sparse','dense','graph','invalid','memory'}
        for c in d['comparisons'].values():assert sha(c['report'])==c['sha256']
        reports={k:json.loads(Path(v['report']).read_text()) for k,v in d['comparisons'].items()}
        c=reports['chunks'];assert c['verification_complete'] and not c['differences']
        assert (c['fixtures'],c['groups'],len(c['rejections']))==(1564,11589,30)
        assert Counter(tuple(f[k] for k in keys) for f in c['inventory']+c['rejections'])==expected
        assert all(f['passed'] and f['metric']=='precomputed' and f['case'] in [13,14] and f['layout']==1 for f in c['rejections'])
        for p,v in c['source_sha256'].items():assert sha(p)==v,p
        guards=reports['budget_invalid'];assert guards['verification_complete'] and len(guards['checks'])==3 and all(f['passed'] and f['source_error'] for f in guards['checks'])
        m=reports['core_memory'];assert m['verification_complete']
        assert (m['rows'],m['requested_neighbors'],m['expected_batch_rows'],m['expected_batches'])==(4000,4000,16,250)
        assert m['working_memory_mib']==1 and m['unbatched_native_core_bytes']==192000000
        assert m['unbatched_native_core_bytes']>m['limit_bytes'] and 0<m['peak_working_set_bytes']<128*1024**2
        s=reports['sparse'];assert s['verification_complete'] and not s['differences']
        assert (s['fixtures'],s['groups'],len(s['rejections']))==(615,3945,120)
        assert all(f['passed'] for f in s['rejections'])
        assert len(reports['dense']['checks'])==432 and all(f['passed'] for f in reports['dense']['checks'])
        graph=reports['graph'];assert (graph['configurations'],graph['groups'],len(graph['certificates']))==(1280,6400,4)
        invalid=reports['invalid'];assert invalid['verification_complete'] and len(invalid['checks'])==13 and all(f['passed'] for f in invalid['checks'])
        wide=reports['memory'];assert wide['verification_complete'] and wide['dense_equivalent_bytes']==16000000000 and 0<wide['peak_working_set_bytes']<128*1024**2
        summary[d['profile']]=dict(fixtures=1564,groups=11589,rejections=30,core_memory_peak_bytes=m['peak_working_set_bytes'],feature_memory_peak_bytes=wide['peak_working_set_bytes'])
        profiles.append(d)
    assert {p['profile'] for p in profiles}=={'checked','optimized'}
    for key in ['inputs_sha256','source_sha256','archive_sha256','compiler_sha256','shim_sha256']:assert profiles[0][key]==profiles[1][key],key
    if args.report:args.report.write_text(json.dumps(dict(verified=True,profiles=summary,native_programs=PROGRAMS,reports_sha256={str(p):sha(p) for p in args.reports}),indent=2)+'\n')
    print('Frozen OPTICS core chunk profiles and 1594-case budget inventory PASS')
if __name__=='__main__':main()
