"""Audit paired CSR diffusion evidence and exact seeded fixture coverage."""
import argparse,hashlib,itertools,json
from pathlib import Path
from collections import Counter
from check_sparse_label_diffusion_profiles import ROOT,MODULES,PROGRAMS
from probe_sparse_label_diffusion import fixtures
from check_sparse_label_diffusion_invalid import GUARDS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prefix',type=Path,required=True);args=ap.parse_args();parents=[];profiles={}
    expected=Counter(tuple(sorted(dict(cfg,query_storage=q).items())) for seed in [0,7,42,2026,314159] for _,_,_,cfg in fixtures(seed) for q in range(3))
    for profile in ['checked','optimized']:
        path=Path(str(args.prefix)+'_'+profile+'.json');parent=json.loads(path.read_text());parents.append(parent)
        assert parent['verification_complete'] and parent['scope']==MODULES and len(MODULES)==2
        assert {r['program'] for r in parent['native']}==set(PROGRAMS) and all(r['passed'] for r in parent['native'])
        assert parent['facade_verified'] and parent['example_verified']
        assert all(sha(ROOT/p)==d for p,d in parent['inputs_sha256'].items())
        assert all(sha(p)==d for p,d in parent['source_sha256'].items()) and all(sha(p)==d for p,d in parent['dependency_modules_sha256'].items())
        reports={}
        for key,entry in parent['comparisons'].items():
            assert sha(entry['report'])==entry['sha256'];reports[key]=json.loads(Path(entry['report']).read_text())
            assert reports[key].get('executable_sha256',reports[key].get('native_sha256'))==entry['executable_sha256']
        assert set(reports)=={'sparse','invalid','legacy'}
        r=reports['sparse'];assert r['verification_complete'] and not r['differences']
        inventory=Counter(tuple(sorted(cfg.items())) for cfg in r['inventory'])
        keys=set(next(iter(expected))) if False else None
        rejected=Counter(tuple(sorted({k:v for k,v in cfg.items() if k not in ['source_error','passed']}.items())) for cfg in r['source_rejections'])
        assert inventory+rejected==expected
        assert r['fixtures']==3160 and r['passed_groups']==22120 and len(r['source_rejections'])==80 and r['nonfinite_probability_entries']==2128
        assert all(c['passed'] for c in r['source_rejections'])
        assert all(sha(p)==d for p,d in r['source_sha256'].items()) and all(sha(p)==d for p,d in r['inputs_sha256'].items())
        invalid=reports['invalid'];assert invalid['verification_complete'] and len(invalid['checks'])==len(GUARDS)
        assert {c['case'] for c in invalid['checks']}==set(GUARDS) and all(c['passed'] and c['source_error'] for c in invalid['checks'])
        assert len(reports['legacy']['checks'])==120 and all(c['passed'] for c in reports['legacy']['checks'])
        profiles[profile]=dict(report_sha256=sha(path),fixtures=r['fixtures'],groups=r['passed_groups'],query_rejections=80,input_rejections=len(GUARDS),nan_entries=2128,legacy_groups=120)
    assert parents[0]['inputs_sha256']==parents[1]['inputs_sha256'] and parents[0]['archive_sha256']==parents[1]['archive_sha256']
    result=dict(verified=True,modules=MODULES,native_programs=PROGRAMS,profiles=profiles,frozen_inputs=len(parents[0]['inputs_sha256']))
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result,indent=2)+'\n');print('Paired CSR label diffusion audits PASS')


if __name__=='__main__':main()
