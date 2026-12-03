"""Check CSR neighbor profile manifests, hashes, scopes and reference coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for key in ['prefix', 'archive', 'compiler', 'shim']:
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    import sklearn, numpy, scipy
    from check_sparse_fitted_knn_profiles import MODULES, PROGRAMS, GUARDS, SUITES, dependency_scope
    from compare_sparse_radius import fixtures as radius
    from compare_sparse_fitted_knn_graphs import fixtures as fitted_graphs
    from compare_sparse_neighbor_transformers import fixtures as transformers
    from check_sparse_transformer_invalid_inputs import GUARDS as TRANSFORMER_GUARDS
    from check_sparse_radius_invalid_inputs import GUARDS as RADIUS_GUARDS
    from compare_sparse_knn import fixtures as supervised
    from compare_sparse_neighbors import fixtures
    from compare_sparse_chains import fixtures as chains
    seeds = [0, 7, 42, 2026, 314159]
    expected = {name: sum(sum(1 for _ in generator(seed)) for seed in seeds)
                for name, generator in [('transformers', transformers), ('radius', radius), ('supervised', supervised), ('sparse', fixtures), ('chains', chains)]}
    assert MODULES == dependency_scope() and len(MODULES) == 35
    verified, parents = {}, []
    for profile in ['checked', 'optimized']:
        path = Path(str(args.prefix)+'_'+profile+'.json')
        parent = json.loads(path.read_text())
        assert parent['verification_complete'] and parent['facade_verified']
        assert parent['profile'] == profile and parent['rebuilt_scope'] == MODULES
        assert parent['optimized_scope'] == (MODULES if profile == 'optimized' else [])
        assert parent['archive_sha256'] == sha(args.archive)
        assert parent['compiler_sha256'] == sha(args.compiler)
        assert parent['shim_sha256'] == sha(args.shim)
        assert [parent[name] for name in ['sklearn','numpy','scipy']] == [sklearn.__version__,numpy.__version__,scipy.__version__]
        for name, digest in parent['inputs_sha256'].items():assert sha(ROOT/name) == digest, name
        for field in ['source_sha256', 'dependency_modules_sha256']:
            for name, digest in parent[field].items():assert sha(name) == digest, name
        assert {item['program'] for item in parent['native']} == set(PROGRAMS)
        assert all(item['passed'] for item in parent['native'])
        assert {item['case']:item['expected'] for item in parent['sparse_guards']} == GUARDS
        assert all(item['passed'] for item in parent['sparse_guards'])
        assert set(parent['comparisons']) == {suite[0] for suite in SUITES}
        children = {}
        for name, reference in parent['comparisons'].items():
            assert sha(reference['report']) == reference['sha256']
            child = json.loads(Path(reference['report']).read_text())
            assert child['executable_sha256'] == parent['drivers_sha256'][reference['driver']]
            if name in expected:
                assert child['verification_complete'] and child['fixtures'] == expected[name]
                assert child['checks'] and all(item['passed'] for item in child['checks'])
                assert {item['seed'] for item in child['checks']} == set(seeds)
                if name=='transformers':
                    keys=lambda item: json.dumps({key:value for key,value in item.items() if key not in {'name','passed','error','message'}},sort_keys=True)
                    wanted=Counter(keys(cfg) for seed in seeds for _,_,cfg in transformers(seed))
                    actual=Counter(keys(item) for item in child['checks'])
                    actual.update({key:6*count for key,count in Counter(keys(item) for item in child['source_rejections']).items()})
                    assert actual==Counter({key:6*count for key,count in wanted.items()})
                    assert {item['family'] for item in child['checks']}=={0,1}
                    assert {item['mode'] for item in child['checks']}=={0,1}
                    assert {item['metric'] for item in child['checks']}==set(range(10))
                    assert {item['training'] for item in child['checks']}=={0,1,2,3}
                    assert {item['query'] for item in child['checks']}==set(range(7))
                    assert any(item['mutate'] for item in child['checks'])
                if name in {'radius','supervised'}:
                    assert {item['mode'] for item in child['checks']} == {0,1}
                    assert {item['weights'] for item in child['checks']} == {0,1}
                    assert {item['kind'] for item in child['checks']} == {0,1,2,3}
                if name in {'radius','sparse','supervised'}:
                    assert {item['metric'] for item in child['checks']} == set(range(12 if name=='radius' else 8))
                    assert {item['training'] for item in child['checks']} == {0,1,2,3}
                    assert {item['query'] for item in child['checks']} == {0,1,2,3,4}
                    assert any(item['mutate'] for item in child['checks'])
                children[name] = dict(fixtures=child['fixtures'], checks=len(child['checks']),
                                      source_rejections=len(child['source_rejections']))
            elif name=='fitted_graphs':
                inventory=[dict(cfg,family=family) for seed in seeds for _,cfg in fitted_graphs(seed) for family in range(3)]
                assert child['verification_complete'] and child['fixtures']==len(inventory)==1350
                assert child['inventory']==inventory and child['passed_groups']==3*len(inventory)==4050
                assert not child['differences']
                assert child['validator_sha256']==sha(ROOT/'validation/compare_sparse_fitted_knn_graphs.py')
                for source,digest in child['source_sha256'].items():assert sha(source)==digest,source
                children[name]=dict(fixtures=child['fixtures'],groups=child['passed_groups'])
            elif name=='transformer_invalid':
                assert child['verification_complete'] and child['count']==len(TRANSFORMER_GUARDS)==18
                assert {item['case']:item['expected'] for item in child['checks']}==TRANSFORMER_GUARDS
                assert all(item['passed'] for item in child['checks'])
                assert child['source_rejections']==17 and child['native_contracts']==1
                assert sum(item['source'] is not None for item in child['checks'])==17
                children[name]=dict(checks=18,source_rejections=17,native_contracts=1)
            elif name=='legacy_graph':
                from compare_neighbor_graph import fixtures as graph_fixtures
                assert child['verification_complete'] and child['fixtures']==sum(1 for _ in graph_fixtures())
                assert len(child['checks'])==5*child['fixtures']
                assert all(item['passed'] for item in child['checks'])
                for certificate in child['tie_certificates']:
                    assert certificate['rows']
                    for row in certificate['rows']:
                        assert len(row['source'])==len(row['native'])
                children[name]=dict(fixtures=child['fixtures'],checks=len(child['checks']),exact_distance_tie_certificates=len(child['tie_certificates']))
            elif name=='legacy_graph_invalid':
                assert child['verification_complete'] and child['count']==len(child['checks'])==40
                assert all(item['passed'] for item in child['checks'])
                assert child['retired_contracts']==['CSR features previously required precomputed metric']
                children[name]=dict(checks=40,retired_contracts=2)
            elif name=='radius_invalid':
                assert child['count']==len(child['checks'])==26
                assert child['source_rejections']==23 and child['native_contracts']==3
                assert sum(item['source_rejection'] for item in child['checks'])==23
                assert all(item['diagnostic'].startswith('fscikit-learn:') for item in child['checks'])
                assert len(child['unrepresented_source_dtype_rejections'])==2
                children[name]=dict(checks=26,source_rejections=23,native_contracts=3,unrepresented_dtype_rejections=2)
            elif name in {'invalid','radius_csr_invalid'}:
                assert child['count'] == len(child['checks']) and child['count'] > 0
                assert all(item['passed'] for item in child['checks'])
                if name=='radius_csr_invalid':
                    assert child['verification_complete'] and child['count']==len(RADIUS_GUARDS)
                    assert {item['case']:item['expected'] for item in child['checks']}==RADIUS_GUARDS
                    assert all(item['source']['message'] for item in child['checks'])
                children[name] = dict(checks=child['count'])
            else:
                assert child['strict_parity'] and child['failed_comparison_groups'] == 0
                assert not child['differences'] and child['groups'] > 0
                assert child['configurations'] == len(child['inventory'])
                children[name] = dict(configurations=child['configurations'], groups=child['groups'])
        parents.append(parent)
        verified[profile] = dict(report_sha256=sha(path), suites=children)
    assert parents[0]['inputs_sha256'] == parents[1]['inputs_sha256']
    assert parents[0]['source_sha256'] == parents[1]['source_sha256']
    assert verified['checked']['suites'] == verified['optimized']['suites']
    result = dict(verified=True, archive_sha256=sha(args.archive), audit_sha256=sha(__file__),
                  frozen_repository_inputs=len(parents[0]['inputs_sha256']), profiles=verified,
                  scope='35 rebuilt neighbor integration modules against checked dependencies')
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
