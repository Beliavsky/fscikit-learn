"""Standalone output-name behavior, including sklearn-matched rejections."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import warnings
import numpy as np
from sklearn.decomposition import FactorAnalysis, FastICA, KernelPCA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    x = np.array([[np.sin(i), np.cos(.7*i), np.sin(.37*i)] for i in range(1, 10)])
    checks = []
    for kind, factory in enumerate((FactorAnalysis, FastICA, KernelPCA)):
        for mode in range(3):
            model = factory(n_components=2, **({'max_iter': 1} if kind < 2 else {}))
            if mode:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    model.fit(x)
            try:
                names = model.get_feature_names_out(['a', 'b'] if mode == 2 else ['a', 'b', 'c']).tolist()
                rejected = False
            except (ValueError, AttributeError) as error:
                names, rejected = [], True
                source_error = type(error).__name__
            p = subprocess.run([str(args.executable), str(kind), str(mode)], capture_output=True, text=True)
            passed = p.returncode != 0 if rejected else p.returncode == 0 and p.stdout.splitlines() == names
            checks.append(dict(kind=kind, mode=mode, passed=passed, source_rejected=rejected,
                               source_error=source_error if rejected else None, source_names=names,
                               returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
    args.report.write_text(json.dumps(dict(checks=checks, executable_sha256=hashlib.sha256(
        args.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    assert all(c['passed'] for c in checks), checks
    print('Decomposition names:', len(checks), 'passed')


if __name__ == '__main__':
    main()
