from pathlib import Path
import argparse,functools,hashlib,importlib.util,json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--solver',choices=['sag','saga'],required=True);a=ap.parse_args()
    root=Path('C:/fortran/fscikit-learn')
    spec=importlib.util.spec_from_file_location('warm_reference',root/'validation/compare_logistic_warm.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Native constructor defaults to the integer seed zero. Pin Source too.
    module.LogisticRegression=functools.partial(module.LogisticRegression,random_state=0)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    passed=module.run(a.executable.resolve(),a.report,solver=a.solver)
    assert sha==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=json.loads(a.report.read_text());result['inputs_sha256'][str(Path(__file__).resolve())]=sha
    result['random_state']=0;a.report.write_text(json.dumps(result,indent=2)+'\n')
    raise SystemExit(not passed)

if __name__=='__main__':main()
