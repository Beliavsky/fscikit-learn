"""UTF-8 strict decoding across all text models, scalar encode and stop-word guards."""
import argparse
import json
from pathlib import Path
import subprocess
from sklearn.feature_extraction.text import HashingVectorizer,CountVectorizer,TfidfVectorizer

BAD=[b'\x80',b'\xc2',b'\xe2\x82',b'\xc2 ',b'\xc0\x80',b'\xe0\x80\x80',b'\xf0\x80\x80\x80',
     b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\xf5\x80\x80\x80',b'\xfe',b'\xff',b'\xf0\x9f\x98',b'valid text \x80']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    for which,data in enumerate(BAD):
        for kind,cls in enumerate([HashingVectorizer,CountVectorizer,TfidfVectorizer]):
            try:cls().fit_transform([data])
            except UnicodeDecodeError as e:error=str(e)
            else:raise AssertionError((which,kind,'Source accepted'))
            run=subprocess.run([str(args.executable.resolve()),str(which),str(kind)],capture_output=True,text=True)
            assert run.returncode!=0 and 'valid UTF-8' in run.stdout+run.stderr,(which,kind,run.stdout,run.stderr)
            assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
            cases.append(dict(case=which,model=cls.__name__,oracle='source_failure',source_error=error,passed=True))
    for which,cp in enumerate([-1,0xd800,0x110000],14):
        try:chr(cp).encode('utf-8')
        except (ValueError,UnicodeEncodeError) as e:error=str(e)
        else:raise AssertionError(cp)
        run=subprocess.run([str(args.executable.resolve()),str(which),'0'],capture_output=True,text=True)
        assert run.returncode!=0 and 'invalid Unicode scalar value' in run.stdout+run.stderr
        cases.append(dict(case=which,oracle='source_failure',source_error=error,passed=True))
    run=subprocess.run([str(args.executable.resolve()),'17','0'],capture_output=True,text=True)
    assert run.returncode!=0 and 'valid UTF-8' in run.stdout+run.stderr
    cases.append(dict(case=17,oracle='native_stop_representation_guard',passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'Unicode strict-input/encode guards: PASS',flush=True)

if __name__=='__main__':main()
