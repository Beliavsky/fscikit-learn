"""Wide sparse IsolationForest fitting/scoring peak working set."""
from pathlib import Path
import argparse,hashlib,json,re,subprocess
from check_minibatch_sparse_memory import peak_memory


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);records=[]
    for storage in [1,2]:
        p=subprocess.Popen([str(a.executable),'memory',str(storage)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        stdout,stderr=p.communicate();peak=peak_memory(p);dense=re.search(r'dense_input_bytes\s+(\d+)',stdout)
        passed=p.returncode==0 and 'Wide sparse IsolationForest: PASS' in stdout and dense is not None and int(dense[1])==819200000 and 0<peak<128*1024**2
        records.append(dict(storage=storage,n=512,p=200000,peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_input_bytes=int(dense[1]) if dense else None,returncode=p.returncode,stdout=stdout,stderr=stderr,passed=passed))
    assert sha(a.executable)==digest
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,native_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('Sparse IsolationForest fit memory:',passed,[(r['storage'],r['peak_working_set_bytes']) for r in records],flush=True)
    assert passed


if __name__=='__main__':main()
