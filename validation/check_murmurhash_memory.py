"""Million-key vector/matrix hashing and Source checksum check."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    import numpy as np
    from sklearn.utils import murmurhash3_32
    keys=np.arange(-500000,500000,dtype=np.int32)
    expected=dict(signed_sum=int(murmurhash3_32(keys).sum(dtype=np.int64)),
                  unsigned_sum=int(murmurhash3_32(keys,positive=True).sum(dtype=np.int64)))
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
    actual={}
    for line in stdout.splitlines():
        fields=line.split()
        if fields and fields[0] in expected:actual[fields[0]]=int(fields[1])
    passed=actual==expected and p.returncode==0 and 0<peak<256*1024**2 and 'Million-key vector and matrix MurmurHash workspace: PASS' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=256*1024**2,
        keys=1000000,matrix_shape=[1000,1000],source_checksums=expected,native_checksums=actual,
        returncode=p.returncode,stdout=stdout,stderr=stderr,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('MurmurHash memory:',peak,'bytes, passed:',passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
