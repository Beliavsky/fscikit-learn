"""Check native callable lifecycle diagnostics, including both query storages."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args()
    records=[]
    for case in ['missing','cleared_dense','cleared_csr','cleared_inverse','unknown_sparse']:
        proc=subprocess.run([str(args.executable),case],text=True,capture_output=True)
        message='unknown kernel PCA kernel' if case=='unknown_sparse' else 'kernel PCA callable kernel is not associated'
        passed=(proc.returncode==1 and message in proc.stdout and 'SIGFPE' not in proc.stderr
                and 'Fortran runtime error' not in proc.stderr)
        records.append(dict(case=case,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,passed=passed))
    passed=all(r['passed'] for r in records)
    args.report.write_text(json.dumps(dict(passed=passed,records=records,
        executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('KernelPCA callable lifecycle guards:',len(records),'passed:',passed,flush=True)
    raise SystemExit(not passed)


if __name__=='__main__':
    main()
