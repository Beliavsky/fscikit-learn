"""Controlled complete/average domain failures and current typed restrictions."""
import argparse,subprocess
parser=argparse.ArgumentParser()
parser.add_argument('--executable',required=True)
args=parser.parse_args()
for case in range(1,26):
    result=subprocess.run([args.executable,str(case)],capture_output=True,text=True)
    if case in (15,21):
        assert result.returncode==0,(case,result.stdout,result.stderr)
        continue
    assert result.returncode!=0,(case,result.stdout,result.stderr)
    assert 'ERROR STOP' in result.stderr and 'SIGFPE' not in result.stderr,(case,result.stderr)
print('23 complete/average input guards and 2 explicit zero-merge corrections passed')
