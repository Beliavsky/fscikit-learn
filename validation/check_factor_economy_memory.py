"""Independent process peaks and Source fits for 8-by-32768 FactorAnalysis."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess
import numpy as np
from compare_factor_economy import fixtures,arrays,encode,source,differences

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();measurements=[]
 for number,c in enumerate(fixtures(memory=True)):
  x,q,noise=arrays(c);prefix=a.report.parent/(a.report.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
  inp.write_text(encode(c,x,q,noise));expected=source(c,x,q,noise)
  prefix.with_suffix('.expected.json').write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}))
  p=subprocess.Popen([str(a.executable),str(inp),str(out)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);stdout,stderr=p.communicate()
  from ctypes import wintypes
  class Counters(ctypes.Structure):
   _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
  query=ctypes.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo;query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];query.restype=wintypes.BOOL
  counters=Counters();counters.cb=ctypes.sizeof(counters);assert query(int(p._handle),ctypes.byref(counters),counters.cb),ctypes.get_last_error();peak=counters.PeakWorkingSetSize
  fields=['native_rejection'];maximum=0.
  if p.returncode==0:
   actual={name:np.array(values,dtype=float) for name,*values in [line.split() for line in out.read_text().splitlines()]};fields,maximum=differences(actual,expected,c)
  limit=128*1024**2;passed=p.returncode==0 and not fields and 0<peak<limit
  measurements.append(dict(passed=passed,config=c,peak_working_set_bytes=peak,limit_bytes=limit,avoided_feature_square_bytes=c['p']**2*8,returncode=p.returncode,stdout=stdout,stderr=stderr,fields=fields,maximum_absolute_error=maximum))
  a.report.write_text(json.dumps(dict(status='running',measurements=measurements),indent=2)+'\n')
  assert passed,measurements[-1]
 a.report.write_text(json.dumps(dict(status='passed',measurements=measurements,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
 print('Four wide FactorAnalysis fits and Source comparisons under 128 MiB: PASS')
if __name__=='__main__':main()
