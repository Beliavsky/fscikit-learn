"""Native raw-count binding diagnostics for CSR expected mutual information."""
from pathlib import Path
import argparse,hashlib,json,subprocess


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    cases=[('negative_samples','2 2 0 -1\n1 1 1\n\n\n','n_samples must be nonnegative'),
      ('negative_count','2 2 1 1\n1 2 2\n1\n-1\n','counts must be nonnegative'),
      ('fractional_count','2 2 1 1\n1 2 2\n1\n.5\n','counts must be integral'),
      ('nan_count','2 2 1 1\n1 2 2\n1\nnan\n','counts must be finite'),
      ('inf_count','2 2 1 1\n1 2 2\n1\ninf\n','counts must be finite'),
      ('zero_rows','0 2 0 0\n1\n\n\n','contingency must be nonempty'),
      ('zero_columns','2 0 0 0\n1 1 1\n\n\n','contingency must be nonempty'),
      ('short_total','2 2 1 2\n1 2 2\n1\n1\n','count sum mismatch'),
      ('long_total','2 2 1 1\n1 2 2\n1\n2\n','count sum mismatch'),
      ('out_of_range_count','2 2 1 1\n1 2 2\n1\n1e300\n','count sum mismatch'),
      ('index_bound','2 2 1 2147483647\n1 2 2\n1\n2147483647\n','sample count exceeds native index range')]
    records=[]
    for name,text,message in cases:
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        p=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,text=True,capture_output=True)
        passed=p.returncode==1 and message in p.stdout and 'fscikit-learn:' in p.stdout and 'SIGFPE' not in p.stderr and 'Fortran runtime error' not in p.stderr
        records.append(dict(case=name,input=text,passed=passed,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest(),
        scope='Native nonnegative integral-count contract and index bounds; no parity claim for invalid Source inputs.'),indent=2)+'\n')
    print('CSR expected-information binding guards:',len(records),passed,flush=True);raise SystemExit(not passed)


if __name__=='__main__':main()
