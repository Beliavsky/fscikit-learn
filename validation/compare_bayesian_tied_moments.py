"""Compare the production tied-Wishart update with sklearn's actual private method."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.mixture import BayesianGaussianMixture,_bayesian_mixture

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6'
    requests=[];expected=[];inventory=[]
    for p,k,seed in itertools.product([1,2,3,4,5,8,16,17,32],[1,2,3,4,8,9,16,31],[0,17,203]):
        rng=np.random.RandomState(seed+31*p+7*k);nk=np.exp(rng.uniform(-8,8,k));mprior=float(np.exp(rng.uniform(-4,4)));dprior=p+float(rng.uniform(.1,3));mp=mprior+nk
        mean=rng.normal(size=p);xk=rng.normal(size=(k,p));base=rng.normal(size=(p,p));prior=base@base.T+np.eye(p);base=rng.normal(size=(p,p));sk=base@base.T+np.eye(p)*1e-4
        model=BayesianGaussianMixture(n_components=k,covariance_type='tied');model.covariance_prior_=prior;model.mean_precision_prior_=mprior;model.degrees_of_freedom_prior_=dprior;model.mean_prior_=mean;model.mean_precision_=mp
        model._estimate_wishart_tied(nk,xk,sk)
        expected.append((float(model.degrees_of_freedom_),model.covariances_.copy()));inventory.append(dict(p=p,k=k,seed=seed))
        rows=[[k,p],[mprior,dprior],nk,mp,mean,*prior,*sk,*xk]
        requests.append(''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in rows))
    payload=''.join(requests);proc=subprocess.run([a.executable],input=payload,text=True,capture_output=True);assert proc.returncode==0,proc.stderr
    lines=iter(proc.stdout.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,(degree,cov))in enumerate(zip(inventory,expected)):
        actual_degree=float(next(lines));actual=np.array([[float(v)for v in next(lines).split()]for _ in range(c['p'])]);assert actual.shape==cov.shape
        equal=actual_degree==degree and bool(np.allclose(actual,cov,rtol=3e-12,atol=3e-12));bits=actual_degree==degree and bool(np.array_equal(actual.view(np.uint64),cov.view(np.uint64)))
        if not equal:failures.append(index)
        if not bits:bit_differences.append(index)
        records.append(dict(case=c,native=actual.tolist(),source=cov.tolist(),native_degrees=actual_degree,source_degrees=degree,equal=equal,bit_equal=bits))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(_bayesian_mixture.__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(proc.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian tied moments:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
