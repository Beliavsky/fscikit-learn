"""Precision-Cholesky determinant conventions against the actual sklearn helper."""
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
    inventory=[];wants=[];requests=[]
    for p,k,seed,kind in itertools.product([1,2,3,5,8,17,32,129],[1,2,4],[0,17],range(4)):
        rng=np.random.RandomState(seed+31*p+k);diagonal=np.exp(rng.uniform(-6,6,(k,p)))
        if kind==1:diagonal[:]=diagonal[0]
        elif kind==3:diagonal[:]=diagonal[:,:1]
        matrices=np.array([np.diag(row)for row in diagonal]);value=matrices if kind==0 else matrices[0]if kind==1 else diagonal if kind==2 else diagonal[:,0]
        want=np.broadcast_to(source._compute_log_det_cholesky(value,COVS[kind],p),(k,)).copy();wants.append(want)
        inventory.append(dict(p=p,k=k,seed=seed,covariance=COVS[kind]));requests.append(f'{p} {k} {kind+1}\n'+''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in diagonal))
    payload=''.join(requests);proc=subprocess.run([a.executable],input=payload,text=True,capture_output=True);assert proc.returncode==0,proc.stderr
    lines=proc.stdout.splitlines();assert len(lines)==len(wants);records=[];failures=[];bit_differences=[]
    for index,(c,want,line)in enumerate(zip(inventory,wants,lines)):
        actual=np.fromstring(line,sep=' ');assert actual.shape==want.shape
        equal=bool(np.allclose(actual,want,rtol=3e-14,atol=3e-14));bits=bool(np.array_equal(actual.view(np.uint64),want.view(np.uint64)))
        if not equal:failures.append(index)
        if not bits:bit_differences.append(index)
        records.append(dict(case=c,native=actual.tolist(),source=want.tolist(),equal=equal,bit_equal=bits))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(proc.stdout.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Bayesian precision logdet:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
