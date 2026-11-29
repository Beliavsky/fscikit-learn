"""Source rejections plus the native unallocated-string storage guard."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.exceptions import NotFittedError

CASES={**{f'{k}_unfitted':'label_encoder is not fitted' for k in ['integer','real','string']},
       **{f'{k}_empty_unknown':'unknown label' for k in ['integer','real','string']},
       **{k:'unknown label' for k in ['real_unknown','real_unknown_nan','string_unknown_padding','string_unknown']},
       **{f'{k}_inverse':'invalid encoded label' for k in ['integer','real','string']},
       'unallocated_text':'label text is unallocated'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);args=ap.parse_args();results=[]
    for name,message in CASES.items():
        if name!='unallocated_text':
            dtype=object if name.startswith('string') else float if name.startswith('real') else int
            labels=['a','c'] if dtype==object else [1,3]
            query=['a '] if name=='string_unknown_padding' else ['b'] if dtype==object else [np.nan] if name=='real_unknown_nan' else [2]
            enc=LabelEncoder()
            if 'unfitted' not in name:enc.fit(np.array([] if 'empty' in name else labels,dtype=dtype))
            try:
                if 'inverse' in name:enc.inverse_transform([-1] if name.startswith('integer') else [2])
                else:enc.transform(np.array(query,dtype=dtype))
            except (ValueError,NotFittedError) as error:source_error=str(error)
            else:raise AssertionError((name,'source accepted'))
        else:source_error=None
        run=subprocess.run([str(args.executable.resolve()),name],capture_output=True,text=True)
        assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
        assert 'above upper bound' not in run.stderr and 'Segmentation fault' not in run.stderr,(name,run.stderr)
        results.append(dict(case=name,source_error=source_error,native_diagnostic=message,passed=True,
                            oracle='native_storage_guard' if source_error is None else 'source_rejection'))
    args.report.write_text(json.dumps(dict(verification_complete=True,cases=results),indent=2)+'\n')
    print(len(results),'LabelEncoder rejection/storage guards passed',flush=True)

if __name__=='__main__':main()
