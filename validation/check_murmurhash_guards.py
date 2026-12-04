"""MurmurHash typed scalar/range diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    cases=[('negative_seed','MurmurHash seed must fit uint32'),('large_seed','MurmurHash seed must fit uint32'),
        ('real_seed','MurmurHash seed must be an integer'),('key_low','MurmurHash integer key must fit int32'),
        ('key_high','MurmurHash integer key must fit int32'),('empty_bad_seed','MurmurHash seed must fit uint32')]
    records=[]
    for name,message in cases:
        p=subprocess.run([str(a.executable),name],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        passed=p.returncode==1 and message in p.stdout and 'fscikit-learn:' in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=name,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        scope='Native integer seed binding and int32 key range validation, including empty arrays.'),indent=2)+'\n')
    print('MurmurHash guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
