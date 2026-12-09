"""Raw covariance SVD factors against NumPy; no sign or subspace alignment."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn

def fixtures():
    for seed in [0,7,42]:
        rng=np.random.RandomState(seed)
        for p in [1,2,3,4,7,16,32]:
            a=rng.normal(size=(p,p));q=np.linalg.qr(a)[0]
            matrices=[a@a.T,np.diag(np.arange(1,p+1,dtype=float)),np.zeros((p,p)),
                np.outer(a[:,0],a[:,0]),q@np.diag(np.geomspace(1,1e-14,p))@q.T,
                q@np.diag(np.repeat(np.arange(1,(p+1)//2+1),2)[:p])@q.T,np.eye(p)]
            for kind,c in enumerate(matrices):yield dict(seed=seed,p=p,kind=kind),c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert np.__version__=='2.2.6' and sklearn.__version__=='1.6.1'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    cases=list(fixtures());request=''.join(str(len(c))+'\n'+'\n'.join(' '.join(format(v,'.17g')for v in row)for row in c)+'\n'for _,c in cases)
    proc=subprocess.run([a.executable],input=request,text=True,capture_output=True);assert proc.returncode==0,proc.stderr
    lines=proc.stdout.splitlines();assert len(lines)==len(cases)
    records=[]
    for (config,c),line in zip(cases,lines):
        p=len(c);actual=np.fromstring(line,sep=' ').reshape((p,p),order='F');u,s,vt=np.linalg.svd(c);expected=np.sqrt(s)[:,None]*vt
        # These fixtures are positive semidefinite up to construction rounding.
        reconstruction=np.max(np.abs(actual.T@actual-c),initial=0)/(1+np.max(np.abs(c),initial=0))
        assert reconstruction<3e-12,(config,reconstruction)
        records.append(dict(config=config,covariance=c.tolist(),native=actual.tolist(),source=expected.tolist(),
            reconstruction_error=float(reconstruction),equal=bool(np.allclose(actual,expected,atol=3e-8,rtol=3e-8))))
    source_files=[Path(np.__file__).parent/'linalg/_linalg.py',*Path(np.__file__).parent.glob('linalg/_umath_linalg*.pyd'),
        *Path(np.__file__).parent.parent.glob('numpy.libs/*openblas*.dll')]
    result=dict(cases=len(records),failures=[i for i,r in enumerate(records)if not r['equal']],records=records,
        numpy=np.__version__,sklearn=sklearn.__version__,input_sha256=hashlib.sha256(request.encode()).hexdigest(),
        native_output_sha256=hashlib.sha256(proc.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__),
        source_sha256={str(p):sha(p)for p in source_files})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Raw mixture SVD:',len(records),'cases;',len(result['failures']),'strict differences',flush=True)
    return bool(result['failures'])
if __name__=='__main__':raise SystemExit(main())
