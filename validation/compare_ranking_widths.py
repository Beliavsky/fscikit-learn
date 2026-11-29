"""sklearn matrix ranking with unequal target/score widths and column labels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score,average_precision_score


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exe',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--from-case',type=int,default=1)
    a=ap.parse_args();exe=a.exe.resolve()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [exe,Path(__file__)]}
    rng=np.random.default_rng(5519)
    cases=accepted=rejected=warnings_seen=values=0;maximum=0.
    def case(name,y,p,avg,w=None,vector=False,pos=1):
        nonlocal cases,accepted,rejected,warnings_seen,values,maximum
        n,ky=y.shape;ks=p.shape[1]
        bits=lambda row:' '.join(map(str,np.asarray(row,dtype=np.float64).view(np.int64)))
        lines=[f'{name} {"none" if avg is None else avg}',
            f'{-2 if vector else -1} {n} {ky} {-1 if w is None else len(w)} {int(avg is None)} 0 {pos} 0',str(ks)]
        lines += [bits(row) for row in y]+[bits(row) for row in p]
        if w is not None:lines += [bits(w)]
        cases+=1
        if cases<a.from_case:return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                kwargs={} if name=='roc_auc' else {'pos_label':pos}
                expected=(roc_auc_score if name=='roc_auc' else average_precision_score)(
                    y[:,0] if vector else y,p,average=avg,sample_weight=w,**kwargs)
                error=None
            except (ValueError,TypeError,IndexError,ZeroDivisionError) as exc:error=exc
        warnings_seen+=bool(caught)
        result=subprocess.run([str(exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=60)
        if error is not None:
            assert result.returncode!=0 and 'fscikit-learn:' in result.stdout,(
                cases,name,ky,ks,avg,type(error).__name__,str(error),result.stdout,result.stderr)
            rejected+=1
        else:
            assert result.returncode==0,(cases,name,ky,ks,avg,result.stdout,result.stderr)
            rows=result.stdout.splitlines();actual=np.fromstring(rows[1],sep=' ');expected=np.atleast_1d(expected)
            assert int(rows[0])==len(actual)==len(expected)
            assert np.allclose(actual,expected,rtol=3e-12,atol=3e-13,equal_nan=True),(
                cases,name,ky,ks,avg,actual,expected)
            finite=np.isfinite(actual)&np.isfinite(expected)
            if finite.any():maximum=max(maximum,float(np.max(np.abs(actual[finite]-expected[finite]))))
            accepted+=1;values+=len(actual)
        if cases%100==0:print('Ranking width cases:',cases,flush=True)
    n=12
    for ky in [1,2,3]:
        for ks in [1,2,3,4]:
            for pattern in ['random','zero','constant_rows']:
                y=rng.integers(0,2,(n,ky));p=rng.uniform(0.,1.,(n,ks))
                if pattern=='zero':y[:]=0
                if pattern=='constant_rows':y[:]=np.arange(n)[:,None]%2
                w=rng.uniform(.01,2.,n);w[:2]=0
                for name in ['roc_auc','average_precision']:
                    for avg in ['macro','weighted','micro','samples',None]:
                        for weight in [None,w]:case(name,y,p,avg,weight)
    for ky,ks in [(2,1),(2,3),(3,1),(3,2)]:
        y=np.zeros((n,ky),dtype=int);p=rng.uniform(0.,1.,(n,ks))
        for name in ['roc_auc','average_precision']:
            for avg in ['macro','weighted','samples',None]:
                for w in [np.zeros(n),[np.nan]*n]:case(name,y,p,avg,w)
    y=np.resize([-7,2,9],n).reshape(n,1)
    for ks in [1,2,3,4]:
        p=rng.uniform(0.,1.,(n,ks));w=rng.uniform(.01,2.,n)
        for vector in [False,True]:
            for avg in ['macro','weighted','micro','samples',None]:
                for weight in [None,w]:case('average_precision',y,p,avg,weight,vector=vector)
    for vector in [False,True]:
        for pos in [-1,0,1,2]:case('average_precision',y,p[:,:3],'macro',vector=vector,pos=pos)
        for ks in [1,4]:
            for avg in ['weighted','micro']:case('average_precision',y,p[:,:ks],avg,np.zeros(n),vector=vector)
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=a.from_case==1,from_case=a.from_case,
        sklearn=sklearn.__version__,numpy=np.__version__,cases=cases,
        accepted=accepted,source_rejections=rejected,warning_cases=warnings_seen,values_checked=values,
        max_absolute_error=maximum,inputs_sha256=frozen)
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
