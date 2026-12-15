"""Exercise raw sklearn fixtures without compiling or claiming native parity."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import warnings

import neighbor_parameter_reference as reference
import compare_neighbor_parameter_queries as queries
import compare_neighbor_parameter_outputs as predictions
import numpy as np
import sklearn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=reference.ROOT /
                        'validation/results/neighbor_metric_parameters/source_preflight_report.json')
    parser.add_argument('--grid', choices=['all', 'queries', 'predictions'], default='all')
    args = parser.parse_args()
    assert sklearn.__version__ == '1.6.1'
    paths = [Path(__file__), Path(reference.__file__), Path(queries.__file__),
             Path(predictions.__file__), *reference.reference_inputs()]
    frozen = {str(p.resolve()): reference.sha(p) for p in paths}
    report = dict(status='running',
                  scope='Source-only fixture preflight; no native numerical verification',
                  sklearn=sklearn.__version__, inputs=frozen, grids={})
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.report.write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        if args.grid == 'all':
            # Keep each Source grid in its own process. Invalid native metric
            # inputs must not contaminate subsequent reference computations.
            for grid in ['queries', 'predictions']:
                child_report = args.report.with_name(args.report.stem + '_' + grid + '.json')
                process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                          '--grid', grid, '--report', str(child_report)])
                assert process.returncode == 0, (grid, process.returncode, str(child_report))
                child = json.loads(child_report.read_text())
                assert child['status'] == 'passed_source_only' and child['inputs'] == frozen
                report['grids'].update(child['grids'])
                save()
        for name, module in [('queries', queries), ('predictions', predictions)]:
            if args.grid == 'all' or args.grid != name:
                continue
            accepted = rejected = score_rejected = groups = 0
            unsafe = []
            digest = hashlib.sha256()
            errors = {}
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for index, case in enumerate(module.fixtures()):
                    report['current'] = dict(grid=name, index=index, case=case)
                    data = module.case_data(case) if name == 'queries' else module.matrices(case)
                    try:
                        result = module.source(case, *data) if name == 'queries' else module.source(case, data)
                    except reference.UnsafeSourceGraph as error:
                        accepted += 1
                        unsafe.append(dict(index=index, case=case, source=error.details))
                        continue
                    except (ValueError, TypeError, IndexError, NotImplementedError, np.linalg.LinAlgError) as error:
                        rejected += 1
                        key = reference.error_text(error)
                        errors[key] = errors.get(key, 0) + 1
                        continue
                    accepted += 1
                    values = result if name == 'queries' else result['values']
                    if name == 'predictions':
                        assert len(values) == 7
                        score_rejected += result['score_error'] is not None
                    for value in values:
                        digest.update(np.asarray(value, dtype=np.float64).tobytes())
                        groups += 1
            report['grids'][name] = dict(configurations=index + 1, accepted=accepted,
                                        rejected=rejected, score_rejected=score_rejected,
                                        groups=groups, errors=errors,
                                        unsafe_source_graphs=unsafe,
                                        reference_output_sha256=digest.hexdigest())
            save()
            print(name, json.dumps({k: v for k, v in report['grids'][name].items()
                                    if k not in ['errors', 'unsafe_source_graphs']}),
                  'unsafe Source graphs:', len(unsafe), flush=True)
        assert all(reference.sha(Path(path)) == expected for path, expected in frozen.items())
        report.pop('current', None)
        report['status'] = 'passed_source_only'
        save()
    except BaseException as error:
        report.update(status='failed', error=reference.error_text(error))
        if isinstance(error, reference.UnsafeSourceGraph):
            report['unsafe_source_graph'] = error.details
        save()
        raise


if __name__ == '__main__':
    main()
