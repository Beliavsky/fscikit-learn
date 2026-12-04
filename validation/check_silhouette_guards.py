"""Controlled precomputed-diagonal and native VI-buffer diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();records=[]
    for case,message in [('precomputed_diagonal','precomputed silhouette diagonal must be zero'),
                         ('vi_shape','VI shape differs from features')]:
        p=subprocess.run([str(a.executable),case],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=case,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('Silhouette native guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
