"""Check immutable averaging-control SGDOneClassSVM evidence across build profiles."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checked', type=Path, required=True)
    parser.add_argument('--optimized', type=Path, required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths = [args.checked, args.optimized]
    profiles = [json.loads(p.read_text()) for p in paths]
    assert [p['profile'] for p in profiles] == ['checked', 'optimized']
    for field in ['source_sha256', 'archive_sha256', 'compiler_sha256']:
        assert profiles[0][field] == profiles[1][field], field
    archive=args.build_dir/'gfortran.exe_F638FECF362AB298/fscikit-learn/libfscikit-learn.a'
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    assert sha(archive) == profiles[0]['archive_sha256']
    assert sha(compiler) == profiles[0]['compiler_sha256']
    for path, digest in profiles[0]['source_sha256'].items():
        assert sha(path) == digest, path
    evidence = []
    for profile in profiles:
        assert profile['native'] and all(p['passed'] for p in profile['native'])
        reports = {}
        for key in ['dense', 'sparse', 'guards_memory', 'controls', 'control_traces_memory']:
            item = profile['evidence'][key]
            assert sha(item['report']) == item['sha256'], key
            data = json.loads(Path(item['report']).read_text())
            assert all(c['passed'] for c in data.get('checks', [])), key
            assert not data.get('gaps', []) and data.get('passed', True), key
            for path, digest in data.get('hashes', {}).items():
                if Path(path).suffix.lower() != '.exe':
                    assert sha(path) == digest, (key, path)
            reports[key] = data
        evidence.append(reports)
    left, right = evidence
    a, b = left['dense']['checks'], right['dense']['checks']
    assert len(a) == len(b) == 1008
    for x, y in zip(a, b):
        for field in ['seed', 'case', 'name', 'passed', 'tolerance', 'expected']:
            assert x[field] == y[field], field
        np.testing.assert_allclose(x['actual'], y['actual'],
                                   rtol=x['tolerance'], atol=x['tolerance'])
    a, b = left['sparse'], right['sparse']
    for field in ['cases', 'stages', 'expected']:
        assert a[field] == b[field], field
    assert len(a['cases']) == 4152
    assert {c.get('weight_mode') for c in a['cases']} == {None, 'signed', 'negative', 'zero_sum'}
    assert len(a['actual']) == len(b['actual']) == len(a['expected'])
    assert len(a['checks']) == len(b['checks']) == 9*len(a['actual'])
    for x, y in zip(a['checks'], b['checks']):
        for field in ['stage', 'field', 'passed']:
            assert x[field] == y[field]
    for x, y in zip(a['actual'], b['actual']):
        assert x.keys() == y.keys()
        for field in x:
            if field in ['state', 'predict', 'dense_predict']:
                np.testing.assert_array_equal(x[field], y[field])
            else:
                np.testing.assert_allclose(x[field], y[field], atol=3e-8, rtol=3e-8)
    for report in [left['guards_memory'], right['guards_memory']]:
        assert len(report['guards']) == 14 and all(g['passed'] for g in report['guards'])
        assert report['acceptance_checks'] == 1
        assert 0 < report['peak_working_set_bytes'] < report['limit_bytes'] == 128*1024**2
    assert left['guards_memory']['guards'] == right['guards_memory']['guards']
    assert left['guards_memory']['source_trace'] == right['guards_memory']['source_trace']
    controls, other = left['controls'], right['controls']
    for field in ['cases', 'stages', 'expected']:
        assert controls[field] == other[field], field
    assert len(controls['cases']) == 2496
    assert len(controls['actual']) == len(other['actual']) == len(controls['expected']) == 14976
    assert len(controls['checks']) == len(other['checks']) == 9*14976
    for x, y in zip(controls['checks'], other['checks']):
        for field in ['stage', 'field', 'passed']:
            assert x[field] == y[field]
    for x, y in zip(controls['actual'], other['actual']):
        assert x.keys() == y.keys()
        for field in x:
            if field in ['state', 'predict', 'dense_predict']:
                np.testing.assert_array_equal(x[field], y[field])
            else:
                np.testing.assert_allclose(x[field], y[field], atol=3e-8, rtol=3e-8)
    traces, other_traces = left['control_traces_memory'], right['control_traces_memory']
    assert traces['source_traces'] == other_traces['source_traces']
    assert traces['guards'] == other_traces['guards']
    for report in [traces, other_traces]:
        assert len(report['guards']) == 3 and all(g['passed'] for g in report['guards'])
        assert 0 < report['peak_working_set_bytes'] < report['limit_bytes'] == 128*1024**2
    result = dict(passed=True, selected_source_output_parity=True,
                  project_strict_source_parity=False,
                  archive_sha256=profiles[0]['archive_sha256'],
                  native_programs=[len(p['native']) for p in profiles],
                  sequences=len(controls['cases']), stages=len(controls['actual']),
                  retained_sequences=len(a['cases']), retained_stages=len(a['actual']),
                  groups_per_profile=len(a['checks'])+len(left['dense']['checks'])+len(controls['checks']),
                  rejection_checks_per_profile=17, acceptance_checks_per_profile=1,
                  peak_working_set_bytes=[p['guards_memory']['peak_working_set_bytes'] for p in evidence],
                  lifecycle_peak_working_set_bytes=[p['control_traces_memory']['peak_working_set_bytes'] for p in evidence],
                  input_sha256={str(p): sha(p) for p in paths+[Path(__file__)]})
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
