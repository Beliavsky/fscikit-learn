"""Verify that a million-row, ten-thousand-output CSR target never becomes dense."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    p=subprocess.Popen([str(a.executable)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=p.communicate()
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];query.restype=wintypes.BOOL
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        assert query(int(p._handle),ctypes.byref(counters),counters.cb),ctypes.get_last_error()
        peak=counters.PeakWorkingSetSize
    else:
        import resource
        peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    limit=256*1024**2
    passed=p.returncode==0 and 0<peak<limit and 'Sparse DummyClassifier tests passed' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=limit,
        dense_target_bytes=1000000*10000*8,returncode=p.returncode,stdout=stdout,stderr=stderr,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('Sparse DummyClassifier wide target memory',peak,'bytes; passed',passed,flush=True)
    raise SystemExit(not passed)
if __name__=='__main__':main()
