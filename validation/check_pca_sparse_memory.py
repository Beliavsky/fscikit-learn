"""Tall/wide sparse PCA: implicit centering, ARPACK spectra and linear workspace."""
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
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import PCA
    checks = []
    for shape, option in [((200000, 4096), '--memory-tall'), ((4096, 200000), '--memory-wide')]:
        n, width = shape
        columns = np.arange(n) % width
        values = 1./(2+columns)
        x = csr_matrix((values, columns, np.arange(n+1)), shape=shape)
        model = PCA(n_components=3, svd_solver='auto', random_state=7).fit(x)
        query = x[:3]
        expected = [np.array([model.mean_.sum(), model.explained_variance_.sum(), model.noise_variance_]),
                    model.singular_values_, model.explained_variance_ratio_,
                    model.transform(query).ravel(order='F'), np.sum(model.components_**2, axis=1)]
        p = subprocess.Popen([str(a.executable), option], stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = p.communicate()
        if os.name == 'nt':
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
                    ['PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                     'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
            info = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
            info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            info.restype = wintypes.BOOL
            counters = Counters(); counters.cb = ctypes.sizeof(counters)
            assert info(int(p._handle), ctypes.byref(counters), counters.cb), ctypes.get_last_error()
            peak = counters.PeakWorkingSetSize
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
        errors = []
        lines = stdout.splitlines()
        if p.returncode:
            errors.append('native execution')
        else:
            if lines[0].split() != ['arpack', str(n), str(width), '3']:
                errors.append('solver/dimensions')
            for i, e in enumerate(expected):
                v = np.fromstring(lines[i+1], sep=' ')
                if v.shape != e.shape or not np.allclose(v, e, rtol=3e-7, atol=3e-10):
                    errors.append(f'spectrum/projection check {i}')
            if 'Sparse PCA linear-workspace: PASS' not in stdout:
                errors.append('completion marker')
        if not 0 < peak < 128*1024**2:
            errors.append('128 MiB native working-set bound')
        checks.append(dict(shape=shape, dense_design_bytes=n*width*8, peak_working_set_bytes=peak,
                           limit_bytes=128*1024**2, passed=not errors, errors=errors,
                           returncode=p.returncode, stdout=stdout, stderr=stderr))
        print('Sparse PCA workspace:', shape, peak, 'bytes;', errors, flush=True)
    passed = all(c['passed'] for c in checks)
    a.report.write_text(json.dumps(dict(passed=passed, checks=checks,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()), indent=2)+'\n')
    raise SystemExit(not passed)


if __name__ == '__main__':
    main()
