"""Audit signed CategoricalNB state/output evidence and retained validators."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import sklearn


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checked',type=Path,required=True);ap.add_argument('--optimized',type=Path,required=True)
    ap.add_argument('--build-dir',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();paths=[args.checked,args.optimized]
    profiles=[json.loads(p.read_text()) for p in paths]
    assert [p['profile'] for p in profiles]==['checked','optimized'] and all(p['verification_complete'] for p in profiles)
    for field in ['source_sha256','archive_sha256','compiler_sha256']:assert profiles[0][field]==profiles[1][field]
    for path,digest in profiles[0]['source_sha256'].items():assert sha(path)==digest,path
    assert sha(args.build_dir/'gfortran.exe_F638FECF362AB298/fscikit-learn/libfscikit-learn.a')==profiles[0]['archive_sha256']
    assert sha('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')==profiles[0]['compiler_sha256']
    reports=[]
    for profile in profiles:
        assert all(p['passed'] for p in profile['native']+profile['examples'])
        assert profile['evidence']['category_guards']['passed']
        assert all(c['passed'] for c in profile['evidence']['category_guards']['checks'])
        evidence={}
        for key,item in profile['evidence'].items():
            if not isinstance(item,dict) or 'report' not in item:continue
            assert sha(item['report'])==item['sha256'],key
            data=json.loads(Path(item['report']).read_text());assert data.get('passed',True) and not data.get('gaps',[])
            for field in ['checks','count_certificates','undefined_certificates','label_certificates','batch_equivalence']:
                assert all(c['passed'] for c in data.get(field,[])),(key,field)
            for path,digest in data.get('hashes',{}).items():
                if Path(path).suffix.lower()!='.exe':assert sha(path)==digest,(key,path)
            for path,digest in data.get('source_sha256',{}).items():
                target=Path(path)
                if not target.exists():target=Path(sklearn.__file__).parent/target
                assert sha(target)==digest
            if 'validator_sha256' in data:assert sha(item['script'])==data['validator_sha256']
            evidence[key]=data
        reports.append(evidence)
    left,right=reports;summary={}
    for key,expected_cases,expected_states,tolerance in [('signed',3243,12964,3e-10),('scores',432,864,3e-12)]:
        a,b=left[key],right[key]
        assert len(a['cases'])==len(b['cases'])==expected_cases
        assert len(a['actual'])==len(b['actual'])==expected_states
        for field in ['cases','stages','checks']:assert a[field]==b[field],(key,field)
        assert json.dumps(a['expected'],sort_keys=True)==json.dumps(b['expected'],sort_keys=True)
        for x,y in zip(a['actual'],b['actual']):
            assert x.keys()==y.keys()
            for field in x:
                if field in ['classes','categories','features','prediction']:np.testing.assert_array_equal(x[field],y[field])
                else:np.testing.assert_allclose(x[field],y[field],atol=tolerance,rtol=tolerance,equal_nan=True)
        summary[key]=dict(groups=len(a['checks']),cases=expected_cases,states=expected_states)
    for field in ['source_traces','guards']:assert left['traces_memory'][field]==right['traces_memory'][field]
    for data in [left['traces_memory'],right['traces_memory']]:
        assert len(data['guards'])==3 and all(g['passed'] for g in data['guards'])
        assert 0<data['peak_working_set_bytes']<data['limit_bytes']==128*1024**2
    for key in ['legacy','smoothing']:
        assert left[key]['checks']==right[key]['checks']
        summary[key]=dict(groups=len(left[key]['checks']))
    assert profiles[0]['evidence']['category_guards']['checks']==profiles[1]['evidence']['category_guards']['checks']
    result=dict(passed=True,new_source_and_cross_profile_outputs=True,retained_validators_and_certificates=True,
        project_strict_source_parity=False,archive_sha256=profiles[0]['archive_sha256'],
        native_programs=[len(p['native']) for p in profiles],examples=[len(p['examples']) for p in profiles],evidence=summary,
        groups_per_profile=sum(s['groups'] for s in summary.values()),
        guards_per_profile=3+len(profiles[0]['evidence']['category_guards']['checks']),
        peak_working_set_bytes=[p['traces_memory']['peak_working_set_bytes'] for p in reports],
        input_sha256={str(p):sha(p) for p in paths+[Path(__file__)]})
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
