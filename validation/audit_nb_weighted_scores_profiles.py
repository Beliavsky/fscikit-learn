"""Audit weighted NB score evidence and retained CategoricalNB references."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import sklearn


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checked',type=Path,required=True);ap.add_argument('--optimized',type=Path,required=True)
    ap.add_argument('--build-dir',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[args.checked,args.optimized];profiles=[json.loads(p.read_text()) for p in paths]
    assert [p['profile'] for p in profiles]==['checked','optimized'] and all(p['verification_complete'] for p in profiles)
    for field in ['source_sha256','archive_sha256','compiler_sha256']:assert profiles[0][field]==profiles[1][field]
    for path,digest in profiles[0]['source_sha256'].items():assert sha(path)==digest,path
    assert sha(args.build_dir/'gfortran.exe_F638FECF362AB298/fscikit-learn/libfscikit-learn.a')==profiles[0]['archive_sha256']
    assert sha('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')==profiles[0]['compiler_sha256']
    reports=[]
    for profile in profiles:
        assert all(p['passed'] for p in profile['native']);evidence={}
        for key,item in profile['evidence'].items():
            if not isinstance(item,dict):continue
            assert sha(item['report'])==item['sha256']
            data=json.loads(Path(item['report']).read_text())
            assert data.get('passed',True) and not data.get('gaps',[]) and all(c['passed'] for c in data.get('checks',[]))
            for path,digest in data.get('hashes',{}).items():
                if Path(path).suffix.lower()!='.exe':assert sha(path)==digest
            for path,digest in data.get('source_sha256',{}).items():
                target=Path(path)
                if not target.exists():target=Path(sklearn.__file__).parent/target
                assert sha(target)==digest
            if 'validator_sha256' in data:assert sha(item['script'])==data['validator_sha256']
            evidence[key]=data
        reports.append(evidence)
    a,b=[p['scores'] for p in reports]
    assert len(a['cases'])==len(b['cases'])==432 and len(a['actual'])==len(b['actual'])==864
    assert len(a['checks'])==len(b['checks'])==4320
    for field in ['cases','stages','checks']:assert a[field]==b[field]
    assert json.dumps(a['expected'],sort_keys=True)==json.dumps(b['expected'],sort_keys=True)
    for x,y in zip(a['actual'],b['actual']):
        assert x.keys()==y.keys() and len(x['weighted'])==13
        for field in x:
            if field in ['classes','features','prediction']:np.testing.assert_array_equal(x[field],y[field])
            else:np.testing.assert_allclose(x[field],y[field],atol=3e-12,rtol=3e-12,equal_nan=True)
    guards=[p['guards'] for p in reports]
    assert guards[0]['guards']==guards[1]['guards'] and guards[0]['source_traces']==guards[1]['source_traces']
    assert all(len(p['guards'])==4 and p['nonfinite_acceptance_checks']==2 for p in guards)
    legacy=[p['categorical'] for p in reports];assert legacy[0]['checks']==legacy[1]['checks']
    result=dict(passed=True,new_source_and_cross_profile_outputs=True,retained_categorical_validator=True,
        project_strict_source_parity=False,archive_sha256=profiles[0]['archive_sha256'],
        native_programs=[len(p['native']) for p in profiles],new_groups=4320,score_states=864,
        weighted_score_values=864*13,groups_per_profile=4320+len(legacy[0]['checks']),
        guards_per_profile=4,nonfinite_acceptance_per_profile=2,
        input_sha256={str(p):sha(p) for p in paths+[Path(__file__)]})
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
