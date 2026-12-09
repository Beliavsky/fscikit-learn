"""Positive gamma/beta normalization branches used by Bayesian mixtures."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.special import gammaln,betaln

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert scipy.__version__=='1.15.3'
    values=[1e-300,1e-20,1e-9,.1,.5,1.,1.5,2.,2.5,3.,4.,12.5,13.,32.9,33.,34.,100.,143.01608,170.,171.7,1000.,1e6,1e8,1e20,1e100]
    cases=list(itertools.product(values,repeat=2));rng=np.random.RandomState(471)
    cases += list(zip(np.exp(rng.uniform(-12,12,500)),np.exp(rng.uniform(-12,12,500))))
    payload=''.join(format(x,'.17g')+' '+format(y,'.17g')+'\n'for x,y in cases)
    p=subprocess.run([a.executable],input=payload,text=True,capture_output=True);assert p.returncode==0,p.stderr
    rows=p.stdout.splitlines();assert len(rows)==len(cases);records=[];failures=[]
    for i,((x,y),row)in enumerate(zip(cases,rows)):
        actual=np.array([float(v)for v in row.split()]);expected=np.array([gammaln(x),betaln(x,y)])
        equal=np.isclose(actual,expected,atol=3e-13,rtol=3e-13,equal_nan=True)
        if not np.all(equal):failures.append(i)
        records.append(dict(a=x,b=y,native=actual.tolist(),source=expected.tolist(),equal=equal.tolist(),bit_equal=(actual.view(np.uint64)==expected.view(np.uint64)).tolist()))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result=dict(cases=len(cases),failures=failures,records=records,scipy=scipy.__version__,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        native_output_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Mixture special functions:',len(cases),'cases;',len(failures),'strict differences',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
