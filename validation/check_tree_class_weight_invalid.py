"""Source-paired class-weight failures and native map-storage diagnostics."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from sklearn.tree import DecisionTreeClassifier


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);records=[]
    for mode in ['mode','multi_count','scalar_multi','single_list','unknown_partial','sample_nan','sample_inf','weight_len',
                 'both','preset_map','duplicate','incomplete','map_length']:
        paired=mode not in ('both','preset_map','duplicate','incomplete','map_length')
        source='native owned-map storage diagnostic'
        if paired:
            x=np.arange(16.).reshape(8,2);y=np.array([-7]*5+[4,4,19]);w=np.ones(8);cw=None
            if mode=='mode':cw='balanced_subsample'
            if mode=='multi_count':y=np.column_stack([y,y]);cw=[{}]
            if mode=='scalar_multi':y=np.column_stack([y,y]);cw={}
            if mode=='single_list':cw=[{}]
            if mode=='unknown_partial':cw={-7:1.,999:2.}
            if mode=='sample_nan':w[0]=np.nan
            if mode=='sample_inf':w[0]=np.inf
            if mode=='weight_len':w=w[:3]
            try:DecisionTreeClassifier(class_weight=cw).fit(x,y,sample_weight=w)
            except ValueError as error:source=type(error).__name__
            else:raise AssertionError(('source accepted',mode))
        p=subprocess.run([str(a.executable),mode],capture_output=True,text=True);output=p.stdout+p.stderr
        assert p.returncode and 'fscikit-learn:' in output and 'unexpectedly' not in output,(mode,output)
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(mode,output)
        records.append(dict(mode=mode,paired=paired,source=source,passed=True))
    assert digest==sha(a.executable)
    a.report.write_text(json.dumps(dict(passed=True,guards=records,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('Tree class weights: 8 source-paired and 5 owned-map diagnostics PASS',flush=True)


if __name__=='__main__':main()
