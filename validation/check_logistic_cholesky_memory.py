"""Measure tall CSR logistic Newton-Cholesky; full Hessians are intentional."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    p=subprocess.Popen([str(a.executable)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);stdout,stderr=p.communicate()
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];query.restype=wintypes.BOOL
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        assert query(int(p._handle),ctypes.byref(counters),counters.cb),ctypes.get_last_error();peak=counters.PeakWorkingSetSize
    else:
        import resource
        peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    limit=100000*256*8;passed=p.returncode==0 and 0<peak<limit and 'Tall CSR logistic Newton-Cholesky:' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=limit,
        dense_design_bytes=100000*256*8,dense_hessian_bytes=(3*257)**2*8,returncode=p.returncode,
        stdout=stdout,stderr=stderr,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'test/test_logistic_newton_cholesky_sparse.f90').read_bytes()).hexdigest(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print('Tall CSR logistic Newton-Cholesky memory',peak,'bytes; passed',passed,flush=True);raise SystemExit(not passed)
if __name__=='__main__':main()
