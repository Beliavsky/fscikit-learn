"""CSR/tensor products on designs whose dense copies would occupy 32--40 GB."""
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
    assert p.returncode==0 and 'large safe_sparse_dot: PASS' in stdout,(stdout,stderr)
    assert 0<peak<limit,(peak,limit);assert sha(args.executable)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,passed=True,peak_bytes=peak,limit_bytes=limit,
        a_shape=[50000,100000],b_shape=[100000,40000],a_dense_bytes=40000000000,b_dense_bytes=32000000000,
        output_dense_bytes=16000000000,paths=['CSR_CSR','CSR_tensor','tensor_CSR'],
        scope='per_process' if __import__('os').name=='nt' else 'cumulative_child_high_water',
        executable_sha256=digest),indent=2)+'\n')
    print('large safe_sparse_dot memory',peak,'bytes: PASS',flush=True)

if __name__=='__main__':main()
