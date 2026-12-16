"""Bound peak working set for 128 x 500000 CSC NMF fitting and transforms."""
from pathlib import Path
import argparse,json,subprocess
from check_nmf_sparse_memory import peak_memory
from build_nmf_csc import sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();before=sha(args.executable)
    records=[]
    for solver in ['cd','mu']:
        process=subprocess.Popen([str(args.executable),'memory_'+solver],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        stdout,stderr=process.communicate();peak=peak_memory(process);limit=128*1024**2
        good=process.returncode==0 and 'Large CSC NMF memory case: PASS' in stdout and 0<peak<limit
        records.append(dict(solver=solver,passed=good,returncode=process.returncode,stdout=stdout,stderr=stderr,
                            peak_working_set_bytes=peak,limit_bytes=limit,dense_design_bytes=512000000))
    assert sha(args.executable)==before
    args.report.write_text(json.dumps(dict(passed=all(r['passed'] for r in records),records=records,
                                          executable_sha256=before),indent=2)+'\n')
    print('CSC NMF memory:',[(r['solver'],r['peak_working_set_bytes']) for r in records],flush=True)
    assert all(r['passed'] for r in records)

if __name__=='__main__':main()
