"""Bayesian production Gaussian statistics against sklearn's actual helper."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.mixture import _gaussian_mixture as source
COVS=['full','tied','diag','spherical']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6'
    configs=list(itertools.product([3,11,32,129],[1,3,5,8],[1,2,4],[0,17],range(4),[0.,1e-4]))
    configs += [(257,16,3,seed,kind,1e-4)for seed in [0,17]for kind in range(4)]
    requests=[];wants=[];inventory=[]
    for n,p,k,seed,kind,reg in configs:
        rng=np.random.RandomState(seed+31*n+7*p+k);x=rng.normal(size=(n,p));resp=rng.uniform(size=(n,k));resp/=resp.sum(axis=1)[:,None]
        if seed==17 and k>1:resp[:,-1]=0
        nk,means,cov=source._estimate_gaussian_parameters(x,resp,reg,COVS[kind])
        if kind==1:cov=np.repeat(cov[None,:,:],k,axis=0)
        elif kind==2:cov=np.array([np.diag(v)for v in cov])
        elif kind==3:cov=np.array([np.eye(p)*v for v in cov])
        wants.append((nk,means,cov));inventory.append(dict(n=n,p=p,k=k,seed=seed,covariance=COVS[kind],reg=reg))
        rows=''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in [*x,*resp]);requests.append(f'{n} {p} {k} {kind+1} {reg:.17g}\n'+rows)
    payload=''.join(requests);proc=subprocess.run([a.executable],input=payload,text=True,capture_output=True);assert proc.returncode==0,proc.stderr
    lines=iter(proc.stdout.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,want)in enumerate(zip(inventory,wants)):
        nk=np.fromstring(next(lines),sep=' ');means=np.array([np.fromstring(next(lines),sep=' ')for _ in range(c['k'])]);cov=np.array([[np.fromstring(next(lines),sep=' ')for _ in range(c['p'])]for _ in range(c['k'])]);actual=(nk,means,cov)
        assert all(x.shape==y.shape for x,y in zip(actual,want))
        equal=[bool(np.allclose(x,y,rtol=3e-12,atol=3e-12))for x,y in zip(actual,want)];bits=[bool(np.array_equal(x.view(np.uint64),y.view(np.uint64)))for x,y in zip(actual,want)]
        if not all(equal):failures.append(index)
        if not all(bits):bit_differences.append(index)
        records.append(dict(case=c,native=[v.tolist()for v in actual],source=[v.tolist()for v in want],equal=equal,bit_equal=bits))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(proc.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian Gaussian statistics:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
