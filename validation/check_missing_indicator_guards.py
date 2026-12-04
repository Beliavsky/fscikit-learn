"""MissingIndicator fitted-state, CSR zero-marker and dense-capacity diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();records=[]
    cases=dict(unfitted='MissingIndicator is not fitted',zero_marker='sparse indicator does not support missing_values=0',
               dense_capacity='dense indicator result exceeds native array capacity',
               new_missing='MissingIndicator new missing feature',feature_mismatch='MissingIndicator feature count mismatch')
    for case,message in cases.items():
        p=subprocess.run([str(a.executable),case],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=case,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('MissingIndicator guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
