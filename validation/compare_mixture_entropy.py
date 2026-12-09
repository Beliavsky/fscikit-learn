"""Pairwise row-major entropy for Bayesian mixture responsibility matrices."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();assert np.__version__=='2.2.6'
    cases=[];lines=[];expected=[]
    for seed,n,k,scale in itertools.product([0,7,42],[1,3,17,128,129,1025],[1,2,3,9],[.01,1.,100.]):
        rng=np.random.RandomState(seed+n+k);values=-abs(rng.normal(size=(n,k)))*scale
        cases.append(dict(seed=seed,n=n,k=k,scale=scale));lines.append(f'{n} {k}');lines+=[' '.join(format(v,'.17g')for v in row)for row in values]
        expected.append(float(-np.sum(np.exp(values)*values)))
    p=subprocess.run([a.executable],input='\n'.join(lines)+'\n',text=True,capture_output=True);assert p.returncode==0,p.stderr;actual=np.array([float(v)for v in p.stdout.splitlines()]);expected=np.asarray(expected);assert len(actual)==len(cases)
    failures=np.flatnonzero(~np.isclose(actual,expected,atol=3e-13,rtol=3e-13)).tolist();bits=np.flatnonzero(actual.view(np.uint64)!=expected.view(np.uint64)).tolist();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result=dict(cases=len(cases),failures=failures,bit_differences=bits,inventory=cases,native=actual.tolist(),source=expected.tolist(),
        native_output_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),input_sha256=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Mixture entropy:',len(cases),'cases;',len(failures),'strict differences;',len(bits),'bit differences',flush=True);return bool(failures)
if __name__=='__main__':raise SystemExit(main())
