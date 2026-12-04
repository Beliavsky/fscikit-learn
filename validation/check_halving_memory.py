"""Large-row successive-halving workspace and Source schedule/score check."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    import numpy as np
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV
    from sklearn.linear_model import Ridge
    ids = np.arange(1, 200001)
    x = np.column_stack(((ids % 97)/97., (ids % 11)/11.))
    y = 2*x[:, 0] - .5*x[:, 1] + .01*(ids % 7)
    model = HalvingGridSearchCV(Ridge(solver='svd'),
        dict(alpha=[.0001, .01, .1, .5, 1., 3., 10., 30., 100.], fit_intercept=[True, False]),
        cv=3, scoring='neg_mean_squared_error', factor=3, min_resources=12000,
        max_resources=len(x), random_state=7, refit=False, error_score='raise').fit(x, y)
    p = subprocess.Popen([str(a.executable), '--memory'], stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = p.communicate()
    if os.name == 'nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in
                ['PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
        query = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        assert query(int(p._handle), ctypes.byref(counters), counters.cb), ctypes.get_last_error()
        peak = counters.PeakWorkingSetSize
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    lines = stdout.splitlines()
    passed = p.returncode == 0 and 0 < peak < 256*1024**2
    if passed:
        meta = np.fromstring(lines[0], sep=' ')
        passed = (np.array_equal(meta[:7], [model.n_iterations_, model.n_required_iterations_,
                  model.n_possible_iterations_, model.min_resources_, model.max_resources_,
                  model.n_remaining_candidates_, model.best_index_+1]) and
                  np.isclose(meta[7], model.best_score_, rtol=2e-8, atol=2e-10) and
                  np.array_equal(np.fromstring(lines[1], sep=' '), model.n_candidates_) and
                  np.array_equal(np.fromstring(lines[2], sep=' '), model.n_resources_))
        count = int(lines[3]); passed = passed and count == len(model.cv_results_['params'])
        for i in range(count):
            row = np.fromstring(lines[4+i], sep=' ')
            passed = passed and np.isclose(row[4], model.cv_results_['mean_test_score'][i], rtol=2e-8, atol=2e-10)
    a.report.write_text(json.dumps(dict(passed=bool(passed), rows=len(x), features=2,
        peak_working_set_bytes=peak, limit_bytes=256*1024**2, returncode=p.returncode,
        stdout=stdout, stderr=stderr, executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    print('Halving large-row workspace:', peak, 'bytes; passed:', passed, flush=True)
    raise SystemExit(not passed)


if __name__ == '__main__':
    main()
