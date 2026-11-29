"""Source contraction failures and native storage/allocation guards."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import safe_sparse_dot

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    a=np.ones((1,2));b=np.ones((1,1))
    source={'dense':(a,b),'vector':(a.ravel(),b.ravel()),'tensor':(a.reshape(1,1,2),b),
        'left':(csr_matrix(a),b),'right':(a,csr_matrix(b)),'sparse':(csr_matrix(a),csr_matrix(b))}
    for name in list(source)+['storage_left','storage_right','capacity']:
        error=None
        if name in source:
            try:safe_sparse_dot(*source[name])
            except ValueError as e:error=str(e)
            else:raise AssertionError((name,'Source accepted'))
        message='CSR matmul dimension mismatch' if name=='left' else 'contraction dimension mismatch' if name in source else 'CSR arrays are unallocated' if name.startswith('storage') else 'array exceeds native index range'
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        cases.append(dict(case=name,source_error=error,oracle='source_failure' if error else 'native_binding_guard',passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'safe_sparse_dot rejection/binding guards passed',flush=True)

if __name__=='__main__':main()
