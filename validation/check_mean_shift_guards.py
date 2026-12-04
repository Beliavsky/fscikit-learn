"""MeanShift fitting and prediction binding diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    cases=[('unfitted_predict','MeanShift is not fitted'),('predict_width','MeanShift feature count mismatch'),
        ('empty_predict','X must be nonempty'),('nan_predict','X contains NaN or infinity'),
        ('seed_width','X and y sample counts differ'),('empty_seeds','X must be nonempty'),
        ('far_seeds','no point within MeanShift bandwidth of any seed')]
    records=[]
    for name,message in cases:
        p=subprocess.run([str(a.executable),name],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'fscikit-learn:' in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=name,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        scope='Typed dense fitting/query shape and finite validation.'),indent=2)+'\n')
    print('MeanShift guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
