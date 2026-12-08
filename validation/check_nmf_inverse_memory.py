"""Bound peak memory for NMF/MiniBatchNMF sparse inverse transforms."""
from pathlib import Path
import argparse,hashlib,json,subprocess
from check_nmf_sparse_memory import peak_memory
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 binary=sha(args.executable);runner=sha(__file__);records=[]
 for family in range(2):
  for storage in ['csr','csc']:
   proc=subprocess.Popen([str(args.executable),'memory_'+storage,str(family)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   stdout,stderr=proc.communicate();peak=peak_memory(proc);limit=128*1024**2
   passed=proc.returncode==0 and 'NMF inverse sparse memory passed' in stdout and 0<peak<limit
   records.append(dict(family=family,storage=storage,passed=passed,returncode=proc.returncode,stdout=stdout,stderr=stderr,peak_working_set_bytes=peak,limit_bytes=limit,dense_code_bytes=800000000))
 assert sha(args.executable)==binary and sha(__file__)==runner
 result=dict(passed=all(r['passed'] for r in records),records=records,executable_sha256=binary,runner_sha256=runner,peak_helper_sha256=sha(Path(__file__).with_name('check_nmf_sparse_memory.py')))
 args.report.write_text(json.dumps(result,indent=2)+'\n');print('Sparse inverse memory',[(r['family'],r['storage'],r['peak_working_set_bytes']) for r in records]);assert result['passed']
if __name__=='__main__':main()
