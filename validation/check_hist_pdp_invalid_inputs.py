"""Isolated recursive histogram inspection input-contract checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CASES={
    'unfitted_direct':'is not fitted','unfitted_public':'is not fitted','unfitted_tree':'is not fitted',
    'tree_width':'grid width mismatch','tree_output':'output length mismatch','tree_empty':'tree is empty',
    'tree_mass':'total weight must be one','callback_missing':'recursion callback is unavailable',
    'callback_shape':'recursion grid count mismatch','fit_weights':'explicit fit sample weights',
    'sticky_weights':'explicit fit sample weights','grid_width':'grid width mismatch',
    'target_zero':'target indices must be in 1..n_features','target_large':'target indices must be in 1..n_features',
    'method_bad':'unknown partial dependence method','reg_response':'regressor response_method must be auto',
    'class_response':'unknown partial dependence response_method','recursion_proba':'requires decision_function response',
    'recursion_individual':'only supports average kind','recursion_weights':'recursion does not support sample weights',
}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();checks=[]
    for case,expected in CASES.items():
        run=subprocess.run([str(args.executable.resolve()),case],text=True,capture_output=True)
        text=run.stdout+run.stderr
        assert run.returncode!=0 and 'fscikit-learn:' in text and expected in text,(case,expected,text[-2500:])
        checks.append(dict(case=case,expected=expected,passed=True))
    report=dict(verification_complete=True,checks=checks,native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(checks)} histogram partial-dependence guards passed')
if __name__=='__main__':main()
