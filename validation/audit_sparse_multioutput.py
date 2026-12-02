"""Audit CSR multioutput profile manifests against sources and suite coverage."""
import argparse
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
    import sklearn
    import numpy
    import scipy
    from check_sparse_multioutput_profiles import MODULES, PROGRAMS, GUARDS, dependency_scope
    from check_invalid_inputs import CASES
    from compare_sparse_multioutput import fixtures as sparse
    from compare_multioutput import fixtures as dense
    from compare_classifier_chains import fixtures as chains
    seeds = [0, 7, 42, 2026, 314159]
    expected = {name: sum(sum(1 for _ in generator(seed)) for seed in seeds)
                for name, generator in [('sparse', sparse), ('dense', dense), ('chains', chains)]}
    expected_guards = {case for case in CASES if case.startswith(('mo_', 'cch_', 'rch_'))}
    assert MODULES == dependency_scope()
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
        assert parent['sklearn'] == sklearn.__version__
        assert parent['numpy'] == numpy.__version__ and parent['scipy'] == scipy.__version__
        for name, digest in parent['inputs_sha256'].items():
            assert sha(ROOT/name) == digest, name
        for name, digest in parent['source_sha256'].items():
            assert sha(Path(sklearn.__file__).parent/name) == digest, name
        for name, digest in parent['dependency_modules_sha256'].items():
            assert sha(name) == digest, name
        assert {item['program'] for item in parent['native']} == set(PROGRAMS)
        assert all(item['passed'] for item in parent['native'])
        guards = parent['retained_guards']['checks']
        assert {item['case'] for item in guards} == expected_guards and all(item['passed'] for item in guards)
        assert {item['case']:item['expected'] for item in parent['sparse_guards']} == GUARDS
        assert all(item['passed'] for item in parent['sparse_guards'])
        children = {}
        assert set(parent['comparisons']) == set(expected) | {'incremental', 'categorical'}
        for name, reference in parent['comparisons'].items():
            assert sha(reference['report']) == reference['sha256']
            child = json.loads(Path(reference['report']).read_text())
            assert child['sklearn'] == parent['sklearn']
            if name in expected:
                assert child['fixtures'] == expected[name], (name, child['fixtures'], expected[name])
                assert child['checks'] and all(item['passed'] for item in child['checks'])
                assert {item['seed'] for item in child['checks']} == set(seeds)
                if name == 'sparse':
                    assert {item['sparse_layout'] for item in child['checks']} == {0, 1}
                    assert {item['base'] for item in child['checks'] if item['mode'] == 0} == {0, 1, 3, 6, 7}
                    assert {item['base'] for item in child['checks'] if item['mode'] == 1} == {2, 5, 6, 7, 8, 9, 10}
                children[name] = dict(fixtures=child['fixtures'], checks=len(child['checks']))
            else:
                assert child['verification_complete'] and child['from_case'] == 1
                assert child['cases'] == child['accepted']+child['source_rejections']
                assert child['accepted'] > 0 and child['values_checked'] > 0
                children[name] = {key: child[key] for key in ['cases', 'accepted', 'source_rejections', 'values_checked']}
        verified[profile] = dict(report_sha256=sha(path), suites=children)
        parents.append(parent)
    assert parents[0]['inputs_sha256'] == parents[1]['inputs_sha256']
    assert parents[0]['source_sha256'] == parents[1]['source_sha256']
    assert verified['checked']['suites'] == verified['optimized']['suites']
    result = dict(verified=True, archive_sha256=sha(args.archive), audit_sha256=sha(__file__),
                  frozen_repository_inputs=len(parents[0]['inputs_sha256']), profiles=verified,
                  scope='13 rebuilt integration modules against a checked dependency archive')
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
