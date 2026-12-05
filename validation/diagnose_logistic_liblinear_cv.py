"""Verify duplicate-C selection-index differences without relaxing comparisons."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def run(report, output):
    audit = json.loads(report.read_text())
    assert audit['solver'] == 'liblinear'
    records = []
    for item in audit['records']:
        if not item['differences']:
            continue
        assert item['differences'] == ['class_best'], item['case']
        actual = {}
        for line in item['native_output'].splitlines():
            name, *values = line.split()
            actual[name] = np.array(list(map(float, values)))
        expected = item['source_expected']
        source_best = np.asarray(expected['class_best'], dtype=int)
        native_best = actual['class_best'].reshape(source_best.shape, order='F').astype(int)
        grid = np.asarray(expected['grid'])
        assert np.array_equal(grid[native_best-1], grid[source_best-1])
        scores = np.asarray(expected['class_scores'])
        native_scores = actual['class_scores'].reshape(scores.shape, order='F')
        if item['config']['refit']:
            native_replay = np.repeat(native_scores.sum(axis=1).argmax(axis=1)[:, None]+1, source_best.shape[1], axis=1)
            source_replay = np.repeat(scores.sum(axis=1).argmax(axis=1)[:, None]+1, source_best.shape[1], axis=1)
        else:
            native_replay = native_scores.argmax(axis=2)+1
            source_replay = scores.argmax(axis=2)+1
        assert np.array_equal(native_best, native_replay)
        assert np.array_equal(source_best, source_replay)
        assert item['metrics']['paths'] < 1e-13
        assert item['metrics']['class_scores'] < 1e-13
        assert item['metrics']['coef'] < 1e-13 and item['metrics']['proba'] < 1e-13
        records.append(dict(case=item['case'], source_best=source_best.tolist(), native_best=native_best.tolist(),
            selected_C_identical=True, first_argmax_replays_verified=True, strict_index_parity=False,
            maximum_path_difference=item['metrics']['paths'], maximum_score_difference=item['metrics']['class_scores'],
            maximum_probability_difference=item['metrics']['proba']))
    output.write_text(json.dumps(dict(report=str(report.resolve()), report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        records=records, diagnostics_verified=True, strict_failures_retained=audit['failures']), indent=2)+'\n')
    print('LIBLINEAR duplicate-C index diagnostics:', len(records), 'cases', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    run(a.report, a.output)
