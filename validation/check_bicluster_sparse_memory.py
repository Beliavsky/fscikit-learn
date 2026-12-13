"""Measure native tall/wide CSR fits, each avoiding a 2.62 GB dense input."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 measurements=[]
 for solver in ['randomized','arpack']:
  for orientation in ['tall','wide']:
   p=subprocess.Popen([str(a.executable),solver,orientation],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);stdout,stderr=p.communicate()
   if os.name=='nt':
    from ctypes import wintypes
    class Counters(ctypes.Structure):
     _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo;query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];query.restype=wintypes.BOOL
    c=Counters();c.cb=ctypes.sizeof(c);assert query(int(p._handle),ctypes.byref(c),c.cb),ctypes.get_last_error();peak=c.PeakWorkingSetSize
   else:
    import resource
    peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
   limit=192*1024**2;passed=p.returncode==0 and 0<peak<limit and 'Spectral sparse bounded memory: PASS' in stdout
   measurements.append(dict(passed=passed,solver=solver,orientation=orientation,peak_working_set_bytes=peak,limit_bytes=limit,dense_input_bytes=160000*2048*8,returncode=p.returncode,stdout=stdout,stderr=stderr))
   a.report.write_text(json.dumps(dict(status='running',measurements=measurements),indent=2)+'\n')
   assert passed,measurements[-1]
 a.report.write_text(json.dumps(dict(status='passed',measurements=measurements,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
 print('Four bounded-memory sparse spectral fits: PASS')
if __name__=='__main__':main()
