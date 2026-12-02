"""Independently check scoped weighted linear multiclass reports against current inputs."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--shim', type=Path, required=True)
    args = parser.parse_args()
    import sklearn
    import numpy
    import scipy
    from check_weighted_linear_multiclass_profiles import MODULES, PROGRAMS, dependency_scope
    from compare_sparse_multiclass import fixtures as sparse
    from compare_sparse_multiclass_regressors import fixtures as regressors
    from compare_weighted_linear_multiclass import fixtures as weighted
    from functools import partial
    from compare_multiclass import fixtures as retained
    seeds = [0, 7, 42, 2026, 314159]
    expected = {key: sum(sum(1 for _ in generator(seed)) for seed in seeds)
        for key, generator in [('weighted_dense',partial(weighted,storage='dense')),('weighted_canonical',partial(weighted,storage='canonical')),('weighted_raw',partial(weighted,storage='raw')),('regressors', regressors), ('sparse', sparse), ('retained', retained)]}
    assert dependency_scope() == MODULES
    verified = {}
    parents = []
    for profile in ['checked', 'optimized']:
        path = Path(str(args.prefix)+'_'+profile+'.json')
        parent = json.loads(path.read_text())
        assert parent['weighted_descendant_guard']['passed']
        for module,digest in parent['dependency_modules_sha256'].items():assert sha(module)==digest,module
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
        assert {item['program'] for item in parent['native']} == set(PROGRAMS)
        assert all(item['passed'] for item in parent['native'])
        guards = parent['retained_guards']['checks']
        assert len(guards) == 97 and all(item['passed'] for item in guards)
        children = {}
        assert set(parent['comparisons']) == set(expected)
        for name, reference in parent['comparisons'].items():
            assert sha(reference['report']) == reference['sha256']
            child = json.loads(Path(reference['report']).read_text())
            assert child['sklearn'] == parent['sklearn']
            assert child['fixtures'] == expected[name], (name, child['fixtures'], expected[name])
            assert child['executable_sha256'] == parent['drivers_sha256']['reference_sparse_multiclass_driver' if name in ['sparse','regressors','weighted_canonical','weighted_raw'] else 'reference_multiclass_driver']
            assert child['checks'] and all(item['passed'] for item in child['checks'])
            assert {item['seed'] for item in child['checks']} == set(seeds)
            children[name] = dict(fixtures=child['fixtures'], checks=len(child['checks']),
                certificates=len(child['certificates']), source_rejections=sum(item['name']=='source_rejection' for item in child['checks']))
        verified[profile] = dict(report_sha256=sha(path), suites=children)
        parents.append(parent)
    assert parents[0]['inputs_sha256'] == parents[1]['inputs_sha256']
    assert parents[0]['source_sha256'] == parents[1]['source_sha256']
    for name in expected:
        for field in ['fixtures', 'checks', 'source_rejections']:
            assert verified['checked']['suites'][name][field] == verified['optimized']['suites'][name][field]
    report = dict(verified=True, archive_sha256=sha(args.archive),
        audit_sha256=sha(Path(__file__)),
        frozen_repository_inputs=len(parents[0]['inputs_sha256']), profiles=verified,
        scope='nine rebuilt integration modules against the checked dependency archive')
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
