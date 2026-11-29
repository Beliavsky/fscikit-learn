"""Source rejection checks and the native uninitialized RNG-state guard."""
import argparse
import json
from pathlib import Path
import subprocess
from sklearn.utils.random import sample_without_replacement

CASES={
 'negative_population':(-1,0,{},'sample population must be nonnegative'),
 'negative_sample':(10,-1,{},'sample count must be nonnegative'),
 'oversample':(10,11,{},'sample count exceeds population'),
 'method':(10,2,dict(method='unknown'),'unknown sampling method'),
 'method_case':(10,2,dict(method='Auto'),'unknown sampling method'),
 'method_padding':(10,2,dict(method='auto '),'unknown sampling method'),
 'negative_seed':(10,2,dict(random_state=-1),'legacy RNG seed must be nonnegative'),
 'large_seed':(10,2,dict(random_state=4294967296),'legacy RNG seed must fit uint32'),
 'unseeded_state':(10,2,None,'legacy RNG is not seeded'),
 'pool_address_overflow':(2**63-1,1,dict(method='pool',random_state=42),'sampling pool exceeds addressable storage'),
 'count_range':(2**63-1,2**31,None,'sample count exceeds native array range')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,(n,k,options,message) in CASES.items():
        source_error=None
        if options is not None:
            try:sample_without_replacement(n,k,**options)
            except ValueError as error:source_error=str(error)
            else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True,
                            oracle=('native_count_guard' if name=='count_range' else 'native_state_guard') if options is None else 'source_rejection'))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'sampling rejection/state guards passed',flush=True)

if __name__=='__main__':main()
