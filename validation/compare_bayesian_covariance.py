"""Production Bayesian covariance updates against all four actual sklearn methods."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.mixture import BayesianGaussianMixture,_bayesian_mixture
COVS=['full','tied','diag','spherical']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6'
    configs=list(itertools.product([1,2,3,5,8,17,32],[1,2,4,9],[0,17,203],range(4)))
    configs += [(129,2,0,kind)for kind in range(4)]
    requests=[];wants=[];inventory=[]
    for p,k,seed,kind in configs:
        rng=np.random.RandomState(seed+31*p+7*k);nk=np.exp(rng.uniform(-8,8,k));mprior=float(np.exp(rng.uniform(-4,4)));dprior=p+float(rng.uniform(.1,3))
        if seed==203:nk[0]=0
        mp=mprior+nk;mean=rng.normal(size=p);xk=rng.normal(size=(k,p));base=rng.normal(size=(p,p));prior=base@base.T+np.eye(p)
        matrices=[]
        for _ in range(k):
            base=rng.normal(size=(p,p));matrices.append(base@base.T+np.eye(p)*1e-4)
        sk=np.array(matrices)
        if kind==1:sk[:]=sk[0]
        elif kind==2:prior=np.diag(np.diag(prior));sk=np.array([np.diag(np.diag(v))for v in sk])
        elif kind==3:prior=np.eye(p)*prior[0,0];sk=np.array([np.eye(p)*v[0,0]for v in sk])
        model=BayesianGaussianMixture(n_components=k,covariance_type=COVS[kind]);model.mean_precision_prior_=mprior;model.degrees_of_freedom_prior_=dprior;model.mean_prior_=mean;model.mean_precision_=mp
        model.covariance_prior_=prior if kind<2 else np.diag(prior)if kind==2 else prior[0,0]
        source_sk=sk if kind==0 else sk[0]if kind==1 else np.array([np.diag(v)for v in sk])if kind==2 else sk[:,0,0]
        getattr(model,'_estimate_wishart_'+COVS[kind])(nk,xk,source_sk)
        degrees=np.broadcast_to(model.degrees_of_freedom_,(k,)).copy();cov=model.covariances_
        if kind==1:cov=np.repeat(cov[None,:,:],k,axis=0)
        elif kind==2:cov=np.array([np.diag(v)for v in cov])
        elif kind==3:cov=np.array([np.eye(p)*v for v in cov])
        wants.append((degrees,cov.copy()));inventory.append(dict(p=p,k=k,seed=seed,covariance=COVS[kind]))
        rows=[[k,p,kind+1],[mprior,dprior],nk,mp,mean,*prior,*sk.reshape(k*p,p),*xk]
        requests.append(''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in rows))
    payload=''.join(requests)
    with tempfile.TemporaryFile(mode='w+',encoding='utf8')as input_file,tempfile.TemporaryFile(mode='w+',encoding='utf8')as output:
        input_file.write(payload);input_file.seek(0)
        proc=subprocess.run([a.executable],stdin=input_file,stdout=output,stderr=subprocess.PIPE,text=True)
        output.seek(0);proc.stdout=output.read()
    assert proc.returncode==0,proc.stderr
    lines=iter(proc.stdout.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,want)in enumerate(zip(inventory,wants)):
        degrees=np.fromstring(next(lines),sep=' ');cov=np.array([[np.fromstring(next(lines),sep=' ')for _ in range(c['p'])]for _ in range(c['k'])]);actual=(degrees,cov)
        assert all(x.shape==y.shape for x,y in zip(actual,want))
        equal=[bool(np.allclose(x,y,rtol=3e-12,atol=3e-12))for x,y in zip(actual,want)];bits=[bool(np.array_equal(x.view(np.uint64),y.view(np.uint64)))for x,y in zip(actual,want)]
        if not all(equal):failures.append(index)
        if not all(bits):bit_differences.append(index)
        records.append(dict(case=c,native=[v.tolist()for v in actual],source=[v.tolist()for v in want],equal=equal,bit_equal=bits))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(_bayesian_mixture.__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(proc.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian covariance:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
