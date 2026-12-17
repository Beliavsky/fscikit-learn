"""Measure deep unbounded tree growth and positive-ccp reconstruction."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    p=subprocess.Popen([str(a.executable),'stress'],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);stdout,stderr=p.communicate()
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
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
    x=np.arange(2049,dtype=float).reshape(-1,1);y=(np.arange(2049)+1)%2
    source=[]
    for cls in [DecisionTreeClassifier,DecisionTreeRegressor]:
        m=cls(random_state=42,ccp_alpha=1e-15).fit(x,y)
        assert m.get_depth()==2048 and m.tree_.node_count==4097 and np.array_equal(m.predict(x),y)
        source.append(dict(type=cls.__name__,depth=m.get_depth(),nodes=m.tree_.node_count))
    limit=128*1024**2;passed=p.returncode==0 and 0<peak<limit and 'Deep iterative trees: PASS' in stdout
    a.report.write_text(json.dumps(dict(passed=passed,peak_working_set_bytes=peak,limit_bytes=limit,
        rows=2049,expected_depth=2048,source=source,returncode=p.returncode,
        stdout=stdout,stderr=stderr,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('Deep iterative tree memory',peak,'bytes; passed',passed,flush=True);raise SystemExit(not passed)
if __name__=='__main__':main()
