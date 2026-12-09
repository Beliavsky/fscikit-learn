"""Default Bayesian data priors against actual sklearn/NumPy estimators."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from numpy.lib import _function_base_impl
from numpy._core import _methods
from sklearn.mixture import BayesianGaussianMixture,_bayesian_mixture
COVS=['full','tied','diag','spherical']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6'
    configs=list(itertools.product([2,3,11,128,129,257,385,769],[1,2,5,16],[0,17],range(3),range(4)))
    configs += [(41,33,17,0,kind)for kind in range(4)]+[(131,129,0,0,kind)for kind in range(4)]
    requests=[];wants=[];inventory=[]
    for n,p,seed,mode,kind in configs:
        rng=np.random.RandomState(seed+31*n+7*p);x=rng.normal(size=(n,p))
        if mode==1:x=x*1e-5+1e6
        elif mode==2:x[:]=np.arange(p)+2.
        model=BayesianGaussianMixture(covariance_type=COVS[kind]);model._check_means_parameters(x);model._checkcovariance_prior_parameter(x)
        mean=model.mean_prior_;cov=model.covariance_prior_
        if kind==2:cov=np.diag(cov)
        elif kind==3:cov=np.eye(p)*cov
        wants.append((mean.copy(),np.atleast_2d(cov).copy()));inventory.append(dict(n=n,p=p,seed=seed,mode=mode,covariance=COVS[kind]))
        requests.append(f'{n} {p} {kind+1}\n'+''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in x))
    payload=''.join(requests)
    with tempfile.TemporaryFile(mode='w+',encoding='utf8')as inp,tempfile.TemporaryFile(mode='w+',encoding='utf8')as output:
        inp.write(payload);inp.seek(0);proc=subprocess.run([a.executable],stdin=inp,stdout=output,stderr=subprocess.PIPE,text=True);output.seek(0);text=output.read()
    assert proc.returncode==0,proc.stderr
    lines=iter(text.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,want)in enumerate(zip(inventory,wants)):
        mean=np.fromstring(next(lines),sep=' ');cov=np.array([np.fromstring(next(lines),sep=' ')for _ in range(c['p'])]);actual=(mean,cov)
        assert all(x.shape==y.shape for x,y in zip(actual,want))
        equal=[bool(np.allclose(x,y,rtol=3e-12,atol=3e-12))for x,y in zip(actual,want)];bits=[bool(np.array_equal(x.view(np.uint64),y.view(np.uint64)))for x,y in zip(actual,want)]
        if not all(equal):failures.append(index)
        if not all(bits):bit_differences.append(index)
        records.append(dict(case=c,native=[v.tolist()for v in actual],source=[v.tolist()for v in want],equal=equal,bit_equal=bits))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(_bayesian_mixture.__file__),numpy_source_sha256={m.__file__:sha(m.__file__)for m in [_function_base_impl,_methods]},input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(text.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian default priors:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
