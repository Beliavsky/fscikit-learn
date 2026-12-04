"""Check borrowed procedure lifecycle, result shape and native memory controls."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();records=[]
    cases=dict(metric_missing='metric procedure is missing',metric_cleared='metric procedure is missing',
               weight_missing='weight procedure is missing',weight_cleared='weight procedure is missing',
               weight_shape='weight procedure returned an invalid shape',
               memory_negative='working memory must be finite and nonnegative',
               memory_nan='working memory must be finite and nonnegative')
    for case,message in cases.items():
        p=subprocess.run([str(a.executable),case],capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=case,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,
        executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest()),indent=2)+'\n')
    print('KNN callback guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
