"""Check the exact stored-entry product/regression inventory and frozen compiled inputs."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    from check_kernel_csr_product_profiles import TESTS
    from compare_kernel_csr_products import fixtures
    from compare_kernel_mixed_products import fixtures as mixed_fixtures
    from compare_dense_kernel_rounding import fixtures as dense_fixtures
    from compare_kernel_dispatch import metadata
    expected=[c for c,_,_ in fixtures()];mixed_expected=[c for c,_,_ in mixed_fixtures()];dense_expected=[metadata(c) for c in dense_fixtures()];profiles=[]
    for name in ['checked','optimized']:
        path=args.directory/(name+'.json');data=json.loads(path.read_text())
        assert data['verification_complete'] and data['profile']==name
        assert [r['program'] for r in data['native']]==TESTS and all(r['passed'] for r in data['native'])
        for key,item in data['evidence'].items():
            assert sha(item['report'])==item['sha256'],key
        product=json.loads(Path(data['evidence']['products']['report']).read_text())
        assert product['verification_complete'] and not product['failures']
        assert product['fixtures']==561 and product['values']==10064
        assert [r['config'] for r in product['records']]==expected
        assert all(r['passed'] for r in product['records'])
        assert sum(r['exact'] for r in product['records'])==96
        mixed=json.loads(Path(data['evidence']['mixed']['report']).read_text())
        assert mixed['verification_complete'] and not mixed['failures']
        assert mixed['fixtures']==964 and mixed['values']==14036
        assert [r['config'] for r in mixed['records']]==mixed_expected
        assert all(r['passed'] for r in mixed['records'])
        assert sum(r['exact'] for r in mixed['records'])==164
        for result in [mixed,product]:
            for source,digest in result['source_sha256'].items():assert sha(source)==digest,source
        dense=json.loads(Path(data['evidence']['dense_rounding']['report']).read_text())
        assert dense['verification_complete'] and not dense['failures']
        assert dense['fixtures']==804 and dense['values']==1349634
        assert [r['config'] for r in dense['records']]==dense_expected
        assert all(r['passed'] for r in dense['records'])
        assert dense['exact_finite_values']==sum(r['exact_finite_values'] for r in dense['records'])
        assert dense['exact_finite_values']>=1294000
        for source,digest in dense['upstream']['files'].items():assert sha(source)==digest,source
        dispatch=json.loads(Path(data['evidence']['dispatch']['report']).read_text())
        assert dispatch['passed'] and not dispatch['failures']
        assert dispatch['configurations']==2005 and dispatch['groups']==6015
        assert dispatch['source_rejections']==276 and all(r['passed'] for r in dispatch['rejections'])
        guards=json.loads(Path(data['evidence']['dispatch_guards']['report']).read_text())
        assert guards['passed'] and len(guards['checks'])==34 and all(r['passed'] for r in guards['checks'])
        pca=json.loads(Path(data['evidence']['kernel_pca']['report']).read_text())
        assert pca['configurations']==216 and not pca['failures']
        # Attribution/docs may be expanded after validation. Every compiled input,
        # compiler, dependency and exercised validator must still be byte-identical.
        for p,digest in data['inputs_sha256'].items():
            if Path(p).name!='THIRD_PARTY_NOTICES.md':assert sha(p)==digest,p
        profiles.append(data)
    assert profiles[0]['inputs_sha256']==profiles[1]['inputs_sha256']
    baseline=args.directory/'baseline.json'
    previous=json.loads(baseline.read_text()) if baseline.exists() else None
    if previous is not None:
        assert previous['fixtures']==804 and len(previous['failures'])==58
    result=dict(verified=True,fixtures=561,values=10064,exact_linear_fixtures=96,
                mixed_fixtures=964,mixed_values=14036,mixed_exact_linear_fixtures=164,
                dense_fixtures=804,dense_values=1349634,
                retained_dispatch_configurations=2005,retained_dispatch_groups=6015,
                dispatch_rejections=276,dispatch_guards=34,kernel_pca_configurations=216,native_programs=len(TESTS),
                profiles={name:sha(args.directory/(name+'.json')) for name in ['checked','optimized']},
                audit_sha256=sha(__file__))
    args.report.write_text(json.dumps(result,indent=2)+'\n');print('Stored-entry CSR kernel audit PASS',flush=True)

if __name__=='__main__':main()
