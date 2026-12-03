"""Bound OPTICS core buffers for 4000 requested neighbors under a 1 MiB budget."""
import argparse,ctypes,hashlib,json,os,subprocess,sys,time
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);peak=0;samples=0
    proc=subprocess.Popen([str(args.executable.resolve()),'memory_core'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=0x08000000 if os.name=='nt' else 0)
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
        api=ctypes.WinDLL('psapi',use_last_error=True);api.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];api.GetProcessMemoryInfo.restype=wintypes.BOOL
        def sample():
            c=Counters();c.cb=ctypes.sizeof(c)
            return c.PeakWorkingSetSize if api.GetProcessMemoryInfo(int(proc._handle),ctypes.byref(c),c.cb) else 0
    else:
        import resource
        def sample():return 0
    deadline=time.monotonic()+180
    while proc.poll() is None:
        value=sample();peak=max(peak,value);samples+=int(value>0)
        if time.monotonic()>deadline:proc.kill();raise TimeoutError('CSR OPTICS memory test exceeded 180 seconds')
        time.sleep(.02)
    output,error=proc.communicate();assert proc.returncode==0,(proc.returncode,output.decode(),error.decode())
    if os.name=='nt':peak=max(peak,sample());assert samples>0
    else:peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    assert b'without full core buffers' in output
    assert peak<128*1024**2,peak
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,rows=4000,features=4000,requested_neighbors=4000,working_memory_mib=1,expected_batch_rows=16,expected_batches=250,unbatched_native_core_bytes=192000000,peak_working_set_bytes=peak,limit_bytes=128*1024**2,samples=samples,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('OPTICS 4000 x 4000 core-neighbor memory PASS:',round(peak/1024**2,2),'MiB peak',flush=True)


if __name__=='__main__':main()
