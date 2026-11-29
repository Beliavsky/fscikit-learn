"""Bound memory for a 50,000 by 100,000 CSR SVD: a dense copy costs 40 GB."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from check_minibatch_sparse_memory import peak_memory

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(args.executable)
    p=subprocess.Popen([str(args.executable.resolve())],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=p.communicate();peak=peak_memory(p);limit=128*1024**2
    assert p.returncode==0 and 'large CSR public randomized SVD: PASS' in stdout,(stdout,stderr)
    assert 0<peak<limit,(peak,limit)
    assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,passed=True,peak_bytes=peak,
        limit_bytes=limit,n_rows=50000,n_cols=100000,range_size=3,dense_design_bytes=40000000000,
        scope='per_process' if __import__('os').name=='nt' else 'cumulative_child_high_water',
        executable_sha256=digest),indent=2)+'\n')
    print('large CSR public SVD memory',peak,'bytes: PASS',flush=True)

if __name__=='__main__':main()
