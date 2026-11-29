"""Source failures and explicit finite/storage/capacity binding guards."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.utils.extmath import randomized_range_finder

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    diagnostics={'size':'randomized range size must be nonnegative','seed':'legacy RNG seed must be nonnegative',
        'seed64':'legacy RNG seed must fit uint32','finite':'randomized range input must be finite',
        'csr_finite':'randomized range input must be finite','csr_storage':'CSR arrays are unallocated',
        'capacity':'randomized range sample exceeds native array range'}
    for name,message in diagnostics.items():
        source_error=None
        if name in ['size','seed','seed64']:
            try:randomized_range_finder(np.ones((2,2)),size=-1 if name=='size' else 1,n_iter=1,
                random_state=-1 if name=='seed' else 4294967296 if name=='seed64' else 0)
            except ValueError as e:source_error=str(e)
            else:raise AssertionError((name,'Source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'Segmentation fault' not in run.stderr and 'above upper bound' not in run.stderr
        cases.append(dict(case=name,oracle='source_failure' if source_error is not None else 'native_binding_guard',
            source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'range rejection/adapter guards passed',flush=True)

if __name__=='__main__':main()
