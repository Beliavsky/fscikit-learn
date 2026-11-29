"""Source failures and explicit native rank/axis-adapter guards."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.utils.extmath import weighted_mode

CASES={
 'empty':([],1,{},'weighted_mode input must be nonempty'),
 'axis_vector':([1,2,3],1,dict(axis=2),'weighted_mode axis out of range'),
 'axis_matrix':(np.arange(4).reshape(2,2),1,dict(axis=-3),'weighted_mode axis out of range'),
 'vector_shape':([1,2,3],[1,2],{},'weighted_mode vector weight shape mismatch'),
 'matrix_shape':(np.arange(6).reshape(3,2),[1,2,3],{},'weighted_mode matrix weight shape mismatch'),
 'flatten_shape':(np.arange(6).reshape(3,2),[1,2],dict(axis=None),'weighted_mode flattened weight shape mismatch'),
 'vector_weight_rank':([1,2,3],np.arange(3).reshape(3,1),{},'weighted_mode vector weight rank mismatch'),
 'scalar_axis':(1,1,{},'weighted_mode scalar input requires flatten'),
 'weight_type':([1,2,3],'bad',{},'weighted_mode requires real, integer or logical numeric data'),
 'weight_rank':(np.arange(6).reshape(3,2),np.ones((2,1,1)),{},'weighted_mode weight rank must be zero, one or two'),
 'input_rank':(None,None,None,'weighted_mode input rank must be zero, one or two'),
 'flatten_axis':(None,None,None,'weighted_mode flatten and axis are mutually exclusive')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,(a,w,options,message) in CASES.items():
        source_error=None
        if options is not None:
            try:weighted_mode(a,w,**options)
            except (ValueError,IndexError,UnboundLocalError) as error:source_error=str(error)
            else:raise AssertionError((name,'source accepted'))
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True,
                            oracle='native_rank_adapter_guard' if options is None else 'source_failure'))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'weighted_mode rejection/adapter guards passed',flush=True)

if __name__=='__main__':main()
