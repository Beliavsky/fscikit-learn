"""Audit frozen paired CSR AffinityPropagation profiles and fixture completeness."""
import argparse,hashlib,itertools,json
from collections import Counter
from pathlib import Path
from check_sparse_affinity_profiles import PROGRAMS
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('reports',nargs=2,type=Path);ap.add_argument('--report',type=Path);args=ap.parse_args();profiles=[];summary={}
    keys=['seed','p','case','layout','query'];expected=Counter()
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        for case,layout,query in itertools.product(range(19),[1,2,3],[0,1]):expected[(seed,7 if case==12 else p,case,layout,query)]+=1
    for path in args.reports:
        d=json.loads(path.read_text());assert d['verification_complete']
        assert d['scope']==['sklearn_cluster','sklearn']
        assert len(PROGRAMS)==len(set(PROGRAMS))==25 and [p['program'] for p in d['native']]==PROGRAMS
        assert all(p['passed'] for p in d['native']) and d['facade_verified'] and d['example_verified'] and d['legacy_guards']==13
        for p,v in d['inputs_sha256'].items():assert sha(ROOT/p)==v,p
        for group in ['source_sha256','dependency_modules_sha256']:
            for p,v in d[group].items():assert sha(p)==v,p
        assert set(d['comparisons'])=={'sparse','dense','noise','invalid','memory'}
        for c in d['comparisons'].values():assert sha(c['report'])==c['sha256']
        reports={k:json.loads(Path(v['report']).read_text()) for k,v in d['comparisons'].items()}
        c=reports['sparse'];assert c['verification_complete'] and not c['differences']
        assert (c['fixtures'],c['groups'])==(570,5460)
        assert Counter(tuple(f[k] for k in keys) for f in c['inventory'])==expected
        for p,v in c['source_sha256'].items():assert sha(p)==v,p
        dense=reports['dense'];assert dense['verification_complete'] and dense['cases']==832 and dense['values_checked']==137483
        noise=reports['noise'];assert noise['verification_complete'] and noise['cases']==30 and noise['noise_values']==27370
        assert noise['max_relative_error']<=3e-15 and noise['atol']==0
        guards=reports['invalid'];assert guards['verification_complete'] and len(guards['checks'])==8 and all(g['passed'] and g['source_error'] for g in guards['checks'])
        m=reports['memory'];assert m['verification_complete']
        assert (m['rows'],m['features'],m['dense_equivalent_bytes'])==(128,1000000,1024000000)
        assert 0<m['peak_working_set_bytes']<128*1024**2
        summary[d['profile']]=dict(fixtures=570,groups=5460,dense_cases=832,noise_cases=30,memory_peak_bytes=m['peak_working_set_bytes'])
        profiles.append(d)
    assert {p['profile'] for p in profiles}=={'checked','optimized'}
    for key in ['inputs_sha256','source_sha256','archive_sha256','compiler_sha256','shim_sha256']:assert profiles[0][key]==profiles[1][key],key
    if args.report:args.report.write_text(json.dumps(dict(verified=True,profiles=summary,native_programs=PROGRAMS,reports_sha256={str(p):sha(p) for p in args.reports}),indent=2)+'\n')
    print('Frozen CSR AffinityPropagation profiles and 570-case inventory PASS')
if __name__=='__main__':main()
