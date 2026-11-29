"""Retained shared SVD core against Source after adding range-finder entry points."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.utils.extmath import randomized_svd

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];errors={};norms=['auto','none','LU','QR']
    for index,((n,p),seed,(power,norm),extra) in enumerate(itertools.product(
            [(20,7),(7,20),(12,12)],[0,42],[(0,'none'),(3,'auto'),(2,'QR'),(4,'LU')],[0,3])):
        a=np.random.RandomState(781+n+p).normal(size=(n,p));rng=np.random.RandomState(seed)
        s_u,s,s_v=randomized_svd(a,2,n_iter=power,n_oversamples=extra,power_iteration_normalizer=norm,random_state=rng)
        continuation=np.array([rng.normal(),rng.uniform()])
        text=' '.join(map(str,[n,p,2,power,extra,norms.index(norm),seed,1]))+'\n'
        text+=' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n'
        run=subprocess.run([str(exe),'core'],input=text,text=True,capture_output=True)
        assert run.returncode==0,(index,run.stdout,run.stderr)
        lines=iter(run.stdout.splitlines());actual={}
        for name in ['s','u','v','continuation']:
            shape=tuple(map(int,next(lines).split()));actual[name]=np.fromstring(next(lines),sep=' ').reshape(shape,order='F')
        c=dict(n=n,p=p,seed=seed,power=power,norm=norm,extra=extra)
        for name,want in [('s',s),('u',s_u),('v',s_v),('continuation',continuation)]:
            if name=='continuation':np.testing.assert_array_equal(actual[name],want)
            else:np.testing.assert_allclose(actual[name],want,atol=2.e-8,rtol=2.e-8,err_msg=str((index,c,name)))
            errors[name]=max(errors.get(name,0.),float(np.max(abs(actual[name]-want),initial=0.)))
            checks.append(dict(fixture=index,field=name,passed=True))
        assert next(lines,None) is None;configs.append(c)
    assert sha(exe)==digest
    source=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),configurations=configs,checks=checks,max_errors=errors,
        executable_sha256=digest,validator_sha256=sha(__file__),source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')}),indent=2)+'\n')
    print(len(configs),'retained SVD fixtures /',len(checks),'groups passed',flush=True)

if __name__=='__main__':main()
