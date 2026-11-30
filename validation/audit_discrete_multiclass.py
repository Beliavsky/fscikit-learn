"""Independently verify completed discrete multiclass profile evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sklearn
from check_discrete_multiclass_profiles import MODULES, PROGRAMS, dependency_scope
from compare_categorical_multiclass import fixtures as categorical_fixtures
from compare_discrete_multiclass import fixtures as discrete_fixtures
from compare_multiclass import fixtures as retained_fixtures

ROOT = Path(__file__).resolve().parents[1]
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--binaries', type=Path, required=True)
    args = parser.parse_args()
    assert MODULES == dependency_scope()
    source = Path(sklearn.__file__).parent
    parents = {}
    counts = {}
    seeds = [0, 7, 42, 2026, 314159]
    expected_counts = {name: sum(1 for seed in seeds for _ in generator(seed))
        for name, generator in [('discrete',discrete_fixtures),('categorical', categorical_fixtures), ('retained', retained_fixtures)]}
    for profile in ['checked', 'optimized']:
        path = Path(str(args.prefix)+'_'+profile+'.json')
        report = json.loads(path.read_text())
        assert report['verification_complete'] and report['profile'] == profile
        assert report['rebuilt_scope'] == MODULES
        assert report['facade_verified'] and len(report['native']) == len(PROGRAMS)
        assert all(item['passed'] for item in report['native'])
        assert len(report['retained_guards']['checks']) == 97
        assert all(item['passed'] for item in report['retained_guards']['checks'])
        assert report['archive_sha256'] == sha(args.archive)
        assert report['compiler_sha256'] == sha('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
        assert report['shim_sha256'] == sha(Path(os.environ['TEMP'])/'fsklearn-locale-probe/windows_locale_copy.o')
        for name, digest in report['inputs_sha256'].items():
            assert sha(ROOT/name) == digest, name
        for name, digest in report['source_sha256'].items():
            assert sha(source/name) == digest, name
        counts[profile] = {}
        for name, reference in report['comparisons'].items():
            assert sha(reference['report']) == reference['sha256']
            child = json.loads(Path(reference['report']).read_text())
            assert child['checks'] and all(item['passed'] for item in child['checks'])
            assert child['fixtures'] == expected_counts[name]
            assert child['executable_sha256'] == report['drivers_sha256']['reference_multiclass_driver']
            if name in ['categorical','discrete']:
                assert {item['seed'] for item in child['checks']} == {0, 7, 42, 2026, 314159}
                assert {item['mode'] for item in child['checks']} == {0, 1, 2}
                assert {item['base'] for item in child['checks']} == ({19} if name=='categorical' else {5,6,7})
            counts[profile][name] = dict(fixtures=child['fixtures'], checks=len(child['checks']),
                certificates=len(child['certificates']), report_sha256=reference['sha256'])
        parents[profile] = report
    for key in ['inputs_sha256', 'source_sha256', 'compiler_sha256', 'shim_sha256', 'archive_sha256']:
        assert parents['checked'][key] == parents['optimized'][key]
    assert parents['optimized']['optimized_scope'] == MODULES

    def run(program):
        binary = args.binaries/'test'/(program+'.exe')
        before = sha(binary)
        result = subprocess.run([str(binary.resolve())], capture_output=True, text=True)
        assert result.returncode == 0, (program, result.stdout, result.stderr)
        assert sha(binary) == before
        return dict(program=program, passed=True, sha256=before)

    with ThreadPoolExecutor(max_workers=4) as pool:
        packaged = list(pool.map(run, PROGRAMS))
    result = dict(verified=True, archive_sha256=sha(args.archive),
        frozen_repository_inputs=len(parents['checked']['inputs_sha256']),
        profiles=counts, packaged=packaged)
    Path(str(args.prefix)+'_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
