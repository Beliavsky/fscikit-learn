"""Mixture real-vector normalization against pinned SciPy, retaining bit differences."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.special import logsumexp
import scipy.special._logsumexp as source

def fixtures():
    for seed,n,scale in itertools.product([0,7,42],[1,2,3,7,8,9,16,31,128,129,257,1025],[1e-12,1.,100.,1e4]):
        rng=np.random.RandomState(seed+n);x=rng.normal(size=n)*scale
        for kind in range(4):
            y=x.copy()
            if kind==1:y[:max(1,n//3)]=max(y)
            if kind==2:y[:]=x[0]
            if kind==3:y[::2]=-np.inf
            yield dict(seed=seed,n=n,scale=scale,kind=kind),y
    for i,x in enumerate([[],[-np.inf],[-np.inf,-np.inf],[np.inf,1.,np.inf],[np.inf,np.nan],
        [np.nan,0.],[0.,-40.],[0.,-745.],[1e308,-1e308],[0.,-0.],[-0.],[-1e308,-1e308]]):
        yield dict(special=i,n=len(x)),np.array(x,dtype=float)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert scipy.__version__=='1.15.3'and np.__version__=='2.2.6'
    cases=list(fixtures());request=''.join(str(len(x))+'\n'+(' '.join(format(v,'.17g')for v in x)+'\n'if len(x)else'')for _,x in cases)
    p=subprocess.run([a.executable],input=request,text=True,capture_output=True);assert p.returncode==0,p.stderr
    lines=p.stdout.splitlines();assert len(lines)==len(cases);records=[]
    for (config,x),line in zip(cases,lines):
        actual=float(line)
        with warnings.catch_warnings():warnings.simplefilter('ignore');want=float(logsumexp(x))
        equal=(np.isnan(actual)and np.isnan(want))or(actual==want)or bool(np.isfinite(actual)and np.isfinite(want)and np.isclose(actual,want,atol=3e-14,rtol=3e-14))
        bit_equal=bool(np.asarray(actual).view(np.uint64)==np.asarray(want).view(np.uint64))
        records.append(dict(config=config,native=actual,source=want,equal=bool(equal),bit_equal=bit_equal))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result=dict(cases=len(records),failures=[i for i,r in enumerate(records)if not r['equal']],bit_differences=[i for i,r in enumerate(records)if not r['bit_equal']],records=records,
        input_sha256=hashlib.sha256(request.encode()).hexdigest(),native_output_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__),
        scipy=scipy.__version__,numpy=np.__version__,source_sha256={source.__file__:sha(source.__file__)})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Mixture log probabilities:',len(records),'cases;',len(result['failures']),'strict differences;',len(result['bit_differences']),'bit differences',flush=True)
    return bool(result['failures'])
if __name__=='__main__':raise SystemExit(main())
