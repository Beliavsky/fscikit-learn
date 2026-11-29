"""Bit-exact inputs and sklearn 1.6.1 multiclass ROC AUC oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    exe = a.exe.resolve()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen = {str(p.resolve()): sha(p) for p in [exe, Path(__file__)]}
    cases = accepted = rejected = warning_cases = values_checked = 0
    max_error = 0.
    rng = np.random.default_rng(66211)
    def case(y, p, method='ovr', avg='macro', w=None, labels=None, max_fpr=None):
        nonlocal cases, accepted, rejected, warning_cases, max_error, values_checked
        y = np.asarray(y, dtype=int)
        p = np.asarray(p, dtype=np.float64)
        n, k = p.shape
        raw = avg is None
        lines = [f'{method} {"none" if raw else avg}',
            f'{n} {k} {-1 if labels is None else len(labels)} '
            f'{-1 if w is None else len(w)} {int(max_fpr is not None)} {int(raw)}',
            ' '.join(map(str, y))]
        bits = lambda row: ' '.join(map(str, np.asarray(row, dtype=np.float64).view(np.int64)))
        lines += [bits(row) for row in p]
        if labels is not None:
            lines += [' '.join(map(str, labels))]
        if w is not None:
            lines += [bits(w)]
        if max_fpr is not None:
            lines += [bits([max_fpr])]
        cases += 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                expected = roc_auc_score(y, p, average=avg, multi_class=method,
                    sample_weight=w, labels=labels, max_fpr=max_fpr)
                error = None
            except (ValueError, TypeError, NotImplementedError, ZeroDivisionError, IndexError) as exc:
                error = type(exc).__name__
        warning_cases += bool(caught)
        actual = subprocess.run([str(exe)], input='\n'.join(lines)+'\n',
                                capture_output=True, text=True, timeout=60)
        if error:
            assert actual.returncode != 0 and 'fscikit-learn:' in actual.stdout, (
                cases, method, avg, error, actual.stdout, actual.stderr)
            rejected += 1
        else:
            assert actual.returncode == 0, (cases, method, avg, actual.stdout, actual.stderr)
            rows = actual.stdout.splitlines()
            value = np.fromstring(rows[1], sep=' ')
            expected = np.atleast_1d(expected)
            assert int(rows[0]) == len(expected) == len(value)
            assert np.allclose(value, expected, rtol=3e-12, atol=3e-13, equal_nan=True), (
                cases, method, avg, expected, value, y, p, w)
            finite = np.isfinite(value) & np.isfinite(expected)
            if finite.any():
                max_error = max(max_error, float(np.max(np.abs(value[finite]-expected[finite]))))
            values_checked += len(value)
            accepted += 1
        if cases % 100 == 0:
            print('ROC AUC cases:', cases, flush=True)
    for k in [3, 4, 9]:
        for n in [k+3, 31, 129]:
            labels = np.arange(k)*3-7
            y = np.resize(labels, n)
            for style in range(3):
                p = rng.uniform(.001, 1., (n, k))
                if style == 1:
                    p = np.round(p*4)+1 # tied probabilities
                elif style == 2:
                    p = np.eye(k)[np.arange(n) % k]
                p /= p.sum(axis=1, keepdims=True)
                weights = rng.uniform(.01, 3., n);weights[:2] = 0
                for method, averages in [('ovo', ['macro', 'weighted']),
                                         ('ovr', ['macro', 'weighted', 'micro', None])]:
                    for avg in averages:
                        for w in [None, weights]:
                            case(y, p, method, avg, w)
                # Explicit absent class exercises OVR NaNs/zero support and
                # OVO observed-pair reduction. Proba columns remain in label order.
                absent = y != labels[-1]
                for method in ['ovo', 'ovr']:
                    for avg in ['macro', 'weighted']:
                        case(y[absent], p[absent], method, avg, labels=labels)
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.array([[.8,.1,.1], [.1,.8,.1], [.1,.1,.8]]*2)
    for method in ['ovo', 'ovr', 'raise', 'unknown']:
        for avg in ['macro','weighted','micro','samples',None,'invalid']:
            case(y,p,method,avg)
    for w in [np.zeros(6), np.ones(5), [np.nan]*6, [np.inf]*6,
              [1.,-1.,1.,-1.,1.,-1.], [2.,-1.,3.,0.,-1.,1.], [0.,0.,1.,0.,0.,1.]]:
        for avg in ['macro','weighted','micro',None]:
            case(y,p,avg=avg,w=w)
    for labels in [[0,1], [0,1,1], [2,1,0], [1,2,3], [], [0,1,2,3]]:
        case(y,p,labels=labels)
    for limit in [0., .5, 1., 2., np.nan, np.inf]:
        case(y,p,max_fpr=limit)
    # Source only checks row sums, accepting negative/out-of-range entries.
    for row in [[-.2,.4,.8], [2.,-1.,0.], [.3,.3,.3],
                [np.nan,.5,.5], [np.inf,0.,0.]]:
        case(y,np.tile(row,(6,1)))
    # np.allclose(1, row_sum) tolerance boundaries and cancellation.
    for delta in [-1.01e-5,-.999e-5,0.,.999e-5,1.01e-5]:
        changed=p.copy();changed[:,0]+=delta;case(y,changed)
    for k in [1,2,3]:
        for avg in ['macro','weighted','micro','samples',None,'invalid']:
            for method in ['raise','ovo','ovr','unknown']:
                binary_y=np.array([0,1,0,1])
                score=np.tile([.2,.8,.0][:k],(4,1))
                case(binary_y,score,method,avg)
    # One observed class and explicitly retained columns; empty OVO pairs.
    for method in ['ovo','ovr']:
        for avg in ['macro','weighted',None]:
            case([0,0,0],p[:3],method,avg,labels=[0,1,2])
    # Wide class reductions cross NumPy's 128-value pairwise split.
    for k in [128,129]:
        y=np.resize(np.arange(k),k+3)
        p=rng.uniform(.01,1.,(len(y),k));p/=p.sum(axis=1,keepdims=True)
        for avg in ['macro','weighted','micro',None]:
            case(y,p,avg=avg)
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,
        cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warning_cases,
        values_checked=values_checked,max_absolute_error=max_error,inputs_sha256=frozen,
        comparison=dict(rtol=3e-12,atol=3e-13,equal_nan=True))
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['inputs_sha256','comparison']}))


if __name__=='__main__':
    main()
