"""Typed pooling callback/inverse binding diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    cases=[('missing_fit','feature pooling callable is not associated'),('missing_transform','feature pooling callable is not associated'),
        ('result_shape','feature pooling callable result length differs from samples'),('unfitted_inverse','FeatureAgglomeration is not fitted'),
        ('inverse_width','FeatureAgglomeration pooled width mismatch'),('inverse_matrix_width','FeatureAgglomeration pooled width mismatch'),
        ('invalid_pool','unknown feature pooling function')]
    records=[]
    for name,message in cases:
        p=subprocess.run([str(a.executable),name],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'fscikit-learn:' in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=name,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        scope='Typed callback result shape/lifetime and native validation; no claim for arbitrary Python callable return ranks.'),indent=2)+'\n')
    print('Feature pooling guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
