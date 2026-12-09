"""Positive real mixture digamma against pinned SciPy, preserving raw bit differences."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.special import digamma

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert scipy.__version__=='1.15.3' and np.__version__=='2.2.6'
    values=[1e-300,1e-20,1e-9,.1,.5,1.,1.5,2.,2.5,3.,4.,9.,10.,11.,16.,100.,1e6,1e17,1e100,1e300]
    values+=list(np.logspace(-12,12,1001))
    values+=list(np.exp(np.random.RandomState(918).uniform(-20,20,3000)))
    for x in [1.,2.,10.,1e17,1.4616321449683623]:
        values += [float(np.nextafter(x,-np.inf)),x,float(np.nextafter(x,np.inf))]
    payload=''.join(format(x,'.17g')+'\n'for x in values)
    p=subprocess.run([a.executable],input=payload,text=True,capture_output=True);assert p.returncode==0,p.stderr
    actual=np.fromstring(p.stdout,sep=' ');assert len(actual)==len(values)
    expected=digamma(values);equal=np.isclose(actual,expected,rtol=3e-14,atol=3e-14,equal_nan=True)
    bits=actual.view(np.uint64)==expected.view(np.uint64)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(values),failures=np.flatnonzero(~equal).tolist(),bit_differences=np.flatnonzero(~bits).tolist(),
        inventory=values,native=actual.tolist(),source=expected.tolist(),numpy=np.__version__,scipy=scipy.__version__,
        input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),
        executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Mixture digamma:',len(values),'cases;',len(report['failures']),'strict differences;',len(report['bit_differences']),'bit differences',flush=True)
    return bool(report['failures'])
if __name__=='__main__':raise SystemExit(main())
