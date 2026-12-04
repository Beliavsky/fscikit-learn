"""Robust correction and reweight state diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    cases=[('unfitted_correct','MCD raw covariance state is not fitted'),('unfitted_reweight','MCD distance state is not fitted'),
           ('length','MCD reweight data and distance lengths differ'),('empty','MCD reweighting selected no samples'),
           ('zero_raw','MCD raw covariance is zero'),('selected_nan','X contains NaN or infinity')]
    records=[]
    for name,message in cases:
        p=subprocess.run([str(a.executable),name],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'fscikit-learn:' in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=name,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        scope='Missing state, row mismatch, empty selection, zero raw covariance and selected NaNs.'),indent=2)+'\n')
    print('Robust postprocess guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
