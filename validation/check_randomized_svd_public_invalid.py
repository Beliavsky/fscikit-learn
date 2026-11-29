"""Source parameter/input rejections and native storage/allocation guards."""
import argparse
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
from sklearn.utils.extmath import randomized_svd

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();cases=[]
    settings={'components':dict(n_components=0),'oversampling':dict(n_oversamples=-1),'iterations':dict(n_iter=-1),
        'normalizer':dict(power_iteration_normalizer='unknown'),'normalizer_padding':dict(power_iteration_normalizer='LU '),
        'seed':dict(random_state=-1),'seed64':dict(random_state=4294967296),'finite':dict(n_iter=0),'empty_sign':{}}
    diagnostics={'components':'invalid randomized SVD component count','oversampling':'oversampling must be nonnegative',
        'iterations':'iteration count must be nonnegative','normalizer':'unsupported randomized SVD normalizer',
        'normalizer_padding':'unsupported randomized SVD normalizer','seed':'legacy RNG seed must be nonnegative',
        'seed64':'legacy RNG seed must fit uint32','finite':'randomized SVD input must be finite',
        'csr_storage':'CSR arrays are unallocated','capacity':'randomized SVD sample exceeds native array range',
        'addition':'invalid randomized SVD component count',
        'empty_sign':'randomized SVD sign selection requires nonempty sample axis'}
    for name,message in diagnostics.items():
        source_error=None
        if name in settings:
            a=np.ones((2,2));options=dict(n_components=1,random_state=0);options.update(settings[name])
            if name=='finite':a[0,0]=np.nan
            if name=='empty_sign':a=np.empty((0,2))
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore');randomized_svd(a,**options)
            except ValueError as e:source_error=str(e)
            else:raise AssertionError((name,'Source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'Segmentation fault' not in run.stderr and 'above upper bound' not in run.stderr
        cases.append(dict(case=name,oracle='source_failure' if source_error is not None else 'native_binding_guard',
            source_error=source_error,native_diagnostic=message,passed=True))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=cases),indent=2)+'\n')
    print(len(cases),'public SVD rejection/adapter guards passed',flush=True)

if __name__=='__main__':main()
