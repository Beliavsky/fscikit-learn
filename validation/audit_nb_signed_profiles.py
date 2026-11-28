"""Verify immutable discrete NB references, retained certificates and profiles."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import sklearn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checked',type=Path,required=True);parser.add_argument('--optimized',type=Path,required=True)
    parser.add_argument('--build-dir',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[args.checked,args.optimized];profiles=[json.loads(p.read_text()) for p in paths]
    assert [p['profile'] for p in profiles]==['checked','optimized']
    assert all(p['verification_complete'] for p in profiles)
    for key in ['source_sha256','archive_sha256','compiler_sha256','reference_cache']:
        assert profiles[0][key]==profiles[1][key],key
    for path,digest in profiles[0]['source_sha256'].items():assert sha(path)==digest,path
    assert sha(args.build_dir/'gfortran.exe_F638FECF362AB298/fscikit-learn/libfscikit-learn.a')==profiles[0]['archive_sha256']
    assert sha('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')==profiles[0]['compiler_sha256']
    cache=profiles[0]['reference_cache'];assert sha(cache['path'])==cache['sha256']
    reports=[]
    for profile in profiles:
        assert all(p['passed'] for p in profile['native']+profile['examples'])
        assert profile['evidence']['bernoulli_guards']['passed'] and profile['evidence']['bernoulli_guards']['guards']==20
        evidence={}
        for key,item in profile['evidence'].items():
            if not isinstance(item,dict) or 'report' not in item:continue
            assert sha(item['report'])==item['sha256'],key
            data=json.loads(Path(item['report']).read_text());assert data.get('passed',True) and not data.get('gaps',[]),key
            assert all(c['passed'] for c in data.get('checks',[])),key
            for field in ['label_certificates','count_certificates','undefined_certificates','batch_equivalence']:
                assert all(c['passed'] for c in data.get(field,[])),(key,field)
            if 'validator_sha256' in data:assert sha(item['script'])==data['validator_sha256']
            hashes=data.get('source_sha256',{})
            if isinstance(hashes,str):
                assert hashes==sha(Path(__file__).resolve().parents[1]/'src/sklearn_naive_bayes.f90')
            else:
                for path,digest in hashes.items():
                    target=Path(path)
                    if not target.exists():target=Path(sklearn.__file__).parent/target
                    assert sha(target)==digest,(key,path)
            for path,digest in data.get('hashes',{}).items():
                if Path(path).suffix.lower()!='.exe':assert sha(path)==digest,(key,path)
            evidence[key]=data
        reports.append(evidence)
    left,right=reports;assert left.keys()==right.keys()
    a,b=left['signed'],right['signed']
    assert len(a['cases'])==len(b['cases'])==6480
    assert len(a['actual'])==len(b['actual'])==len(a['expected'])==25920
    assert len(a['checks'])==len(b['checks'])==427680
    for field in ['cases','stages']:assert a[field]==b[field],field
    # Canonical JSON compares matching NaN/Inf expectations without NaN != NaN.
    assert json.dumps(a['expected'],sort_keys=True)==json.dumps(b['expected'],sort_keys=True)
    for x,y in zip(a['checks'],b['checks']):
        assert (x['stage'],x['field'],x['passed'])==(y['stage'],y['field'],y['passed'])
    for x,y in zip(a['actual'],b['actual']):
        assert x.keys()==y.keys()
        for field in x:
            if field in ['classes','features','predict','dense_predict']:
                np.testing.assert_array_equal(x[field],y[field])
            else:np.testing.assert_allclose(x[field],y[field],atol=3e-10,rtol=3e-10,equal_nan=True)
    for field in ['source_traces','guards']:
        assert left['guards_memory'][field]==right['guards_memory'][field],field
    for data in [left['guards_memory'],right['guards_memory']]:
        assert len(data['guards'])==4 and all(g['passed'] for g in data['guards'])
        assert 0<data['peak_working_set_bytes']<data['limit_bytes']==128*1024**2
    retained={}
    for key in ['legacy_stream','legacy_sparse','legacy_smoothing']:
        x,y=left[key],right[key]
        for field in ['fixtures','snapshots','checks']:assert x[field]==y[field],(key,field)
        assert left[key+'_invalid']['checks']==right[key+'_invalid']['checks']
        retained[key]=dict(groups=len(x['checks']),fixtures=x['fixtures'],stages=x['snapshots'],
                           guards=len(left[key+'_invalid']['checks']))
    x,y=left['bernoulli'],right['bernoulli']
    for field in ['configurations','snapshots','groups','input_sha256','configuration_inventory','reference_provenance','reference_cache_sha256']:
        assert x[field]==y[field],field
    for data in [x,y]:
        assert data['configurations']==20736 and data['snapshots']==38016 and data['groups']==380160
        assert data['source_calls']==0 and data['reference_cache_hits']==20736
        assert data['max_scaled_error']<3e-8
        assert data['reference_cache_sha256']==cache['sha256']
        for path,digest in data['reference_provenance']['files'].items():assert sha(path)==digest
    result=dict(passed=True,new_serialized_source_and_cross_profile_outputs=True,retained_validators_and_certificates=True,
                project_strict_source_parity=False,archive_sha256=profiles[0]['archive_sha256'],
                native_programs=[len(p['native']) for p in profiles],examples=[len(p['examples']) for p in profiles],
                new_sequences=6480,new_stages=25920,new_groups=427680,bernoulli_groups=380160,retained=retained,
                groups_per_profile=427680+380160+sum(item['groups'] for item in retained.values()),
                guards_per_profile=4+20+sum(item['guards'] for item in retained.values()),
                peak_working_set_bytes=[p['guards_memory']['peak_working_set_bytes'] for p in reports],
                reference_cache_sha256=cache['sha256'],input_sha256={str(p):sha(p) for p in paths+[Path(__file__)]})
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
