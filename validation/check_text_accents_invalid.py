import argparse
import json
from pathlib import Path
import subprocess
from sklearn.feature_extraction.text import HashingVectorizer,CountVectorizer,TfidfVectorizer

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    for name,cls in [('hash',HashingVectorizer),('count',CountVectorizer),('tfidf',TfidfVectorizer)]:
        try:cls(strip_accents='invalid').fit_transform(['valid text'])
        except ValueError as e:error=str(e)
        else:raise AssertionError('Source accepted invalid mode')
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and 'unknown strip_accents mode' in run.stdout+run.stderr
        cases.append(dict(case=name,oracle='source_failure',source_error=error,passed=True))
    for name,message in [('unicode','valid UTF-8'),('ascii','valid UTF-8'),('point','invalid Unicode scalar')]:
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr
        assert 'Fortran runtime error' not in run.stderr and 'SIGFPE' not in run.stderr
        cases.append(dict(case=name,oracle='native_representation_guard',passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print('6 accent mode/input guards: PASS',flush=True)

if __name__=='__main__':main()
