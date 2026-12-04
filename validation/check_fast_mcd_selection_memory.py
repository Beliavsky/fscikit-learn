"""Million-row FastMCD support, moments and workspace checks."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    import numpy as np
    from sklearn.covariance import fast_mcd
    x=(np.arange(1,1000001,dtype=np.float64)%1000).reshape(-1,1)
    loc,cov,mask,dist=fast_mcd(x,random_state=7)
    indices=np.arange(1,len(x)+1,dtype=np.int64)
    expected=dict(location=float(loc[0]),covariance=float(cov[0,0]),support_count=int(mask.sum()),
                  index_sum=int(indices[mask].sum()),square_sum=int((indices[mask]**2).sum()),distance_sum=float(dist.sum()))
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
        if fields and fields[0] in expected:actual[fields[0]]=int(fields[1]) if fields[0] in ['support_count','index_sum','square_sum'] else float(fields[1])
    passed=actual.keys()==expected.keys() and all(actual[k]==v if isinstance(v,int) or k in ['location','covariance'] else np.isclose(actual[k],v,rtol=3e-10,atol=3e-10) for k,v in expected.items()) and p.returncode==0 and 0<peak<256*1024**2 and 'Million-row FastMCD selection workspace: PASS' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=256*1024**2,
        rows=1000000,features=1,source_checksums=expected,native_checksums=actual,
        returncode=p.returncode,stdout=stdout,stderr=stderr,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('FastMCD selection memory:',peak,'bytes, passed:',passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
