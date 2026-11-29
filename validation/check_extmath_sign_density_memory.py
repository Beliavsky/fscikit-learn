"""Large in-place factors and sparse density without matrix-sized workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from check_minibatch_sparse_memory import peak_memory

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable)
    process=subprocess.Popen([str(args.executable.resolve())],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    out,err=process.communicate();peak=peak_memory(process);limit=128*1024**2
    assert process.returncode==0 and 'large sign/density: PASS' in out,(out,err)
    n,k,m,nnz=map(int,out.split('PASS',1)[1].split());assert (n,k,m,nnz)==(100000,4,100000000,200000)
    assert 0<peak<limit and sha(args.executable)==before
    args.report.write_text(json.dumps(dict(verification_complete=True,passed=True,svd_rows=n,components=k,
        csr_rows=n,csr_columns=m,stored_entries=nnz,dense_csr_bytes=n*m*8,
        peak_bytes=peak,limit_bytes=limit,executable_sha256=before),indent=2)+'\n')
    print('sign/density memory',peak,'bytes: PASS',flush=True)

if __name__=='__main__':main()
