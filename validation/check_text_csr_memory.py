"""Learned unigram/bigram Count and TF-IDF memory without dense training matrices."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from check_minibatch_sparse_memory import peak_memory

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(args.executable)
    p=subprocess.Popen([str(args.executable.resolve())],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=p.communicate();peak=peak_memory(p);limit=128*1024**2
    assert p.returncode==0 and 'large learned text CSR: PASS' in stdout,(stdout,stderr)
    n,features,nnz=map(int,stdout.split('PASS',1)[1].split());assert n==30000 and features>60000 and nnz==150000
    assert 0<peak<limit,(peak,limit);assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,passed=True,peak_bytes=peak,limit_bytes=limit,
        documents=n,features=features,stored_entries=nnz,dense_bytes=n*features*8,
        scope='per_process' if __import__('os').name=='nt' else 'cumulative_child_high_water',
        executable_sha256=digest),indent=2)+'\n')
    print('learned text CSR memory',peak,'bytes: PASS',flush=True)

if __name__=='__main__':main()
