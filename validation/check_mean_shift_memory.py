"""MeanShift mode search and assignment workspace check."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    p=subprocess.Popen([str(a.executable),'--memory'],stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=p.communicate()
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];query.restype=wintypes.BOOL
        c=Counters();c.cb=ctypes.sizeof(c)
        assert query(int(p._handle),ctypes.byref(c),c.cb),ctypes.get_last_error();peak=c.PeakWorkingSetSize
    else:
        import resource
        peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    passed=p.returncode==0 and 0<peak<256*1024**2 and 'MeanShift 12000 distinct modes without quadratic distance storage: PASS' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=256*1024**2,
        samples=12000,features=1,distinct_modes=12000,quadratic_distance_bytes=12000**2*8,
        returncode=p.returncode,stdout=stdout,stderr=stderr,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('MeanShift neighbor memory:',peak,'bytes, passed:',passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
