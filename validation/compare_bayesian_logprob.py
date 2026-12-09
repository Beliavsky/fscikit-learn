"""Gaussian probability paths, retaining unaligned large-offset cancellation failures."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.mixture import _gaussian_mixture as source
from sklearn.utils import extmath
COVS=['full','tied','diag','spherical']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6'
    configs=[(*c,0)for c in itertools.product([1,3,11,33],[1,2,5,8,17],[1,2,4],[0,17],range(4))]
    configs += [(11,5,2,203,kind,mode)for kind in range(4)for mode in [1,2]]
    configs += [(0,5,2,17,kind,0)for kind in range(4)]+[(3,129,2,0,kind,0)for kind in range(4)]
    requests=[];wants=[];inventory=[]
    for n,p,k,seed,kind,mode in configs:
        rng=np.random.RandomState(seed+31*n+7*p+k);x=rng.normal(size=(n,p));means=rng.normal(size=(k,p));chol=np.array([np.triu(rng.normal(scale=.05,size=(p,p)))for _ in range(k)])
        for c in range(k):np.fill_diagonal(chol[c],np.exp(rng.uniform(-.5,.5,p)))
        if kind==1:chol[:]=chol[0]
        elif kind==2:chol=np.array([np.diag(np.diag(v))for v in chol])
        elif kind==3:chol=np.array([np.eye(p)*v[0,0]for v in chol])
        if mode:x=x+10.**(4*mode);means=means+10.**(4*mode)
        source_chol=chol if kind==0 else chol[0]if kind==1 else np.array([np.diag(v)for v in chol])if kind==2 else chol[:,0,0]
        want=source._estimate_log_gaussian_prob(x,means,source_chol,COVS[kind]);wants.append(want.copy());inventory.append(dict(n=n,p=p,k=k,seed=seed,covariance=COVS[kind],offset_mode=mode))
        requests.append(f'{n} {p} {k} {kind+1}\n'+''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in [*x,*means,*chol.reshape(k*p,p)]))
    payload=''.join(requests)
    with tempfile.TemporaryFile(mode='w+',encoding='utf8')as inp,tempfile.TemporaryFile(mode='w+',encoding='utf8')as output:
        inp.write(payload);inp.seek(0);proc=subprocess.run([a.executable],stdin=inp,stdout=output,stderr=subprocess.PIPE,text=True);output.seek(0);text=output.read()
    assert proc.returncode==0,proc.stderr
    lines=iter(text.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,want)in enumerate(zip(inventory,wants)):
        assert list(map(int,next(lines).split()))==[c['n'],c['k']]
        actual=np.array([np.fromstring(next(lines),sep=' ')for _ in range(c['n'])]).reshape(c['n'],c['k']);assert actual.shape==want.shape
        equal=bool(np.allclose(actual,want,rtol=3e-12,atol=3e-12));bits=bool(np.array_equal(actual.view(np.uint64),want.view(np.uint64)))
        if not equal:failures.append(index)
        if not bits:bit_differences.append(index)
        records.append(dict(case=c,native=actual.tolist(),source=want.tolist(),equal=equal,bit_equal=bits,max_scaled_error=float(np.max(abs(actual-want)/(1+abs(want)),initial=0))))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256={p:sha(p)for p in [source.__file__,extmath.__file__]},input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(text.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian Gaussian probability:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
