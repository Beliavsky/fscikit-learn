"""Generative matrices following dense/CSR fitting and explicit PCA updates."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np,sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import IncrementalPCA

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();records=[]
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();files=[Path(__file__),args.executable,root/'src/sklearn_incremental_pca.f90',root/'app/reference_incremental_probability_driver.f90',Path(sklearn.__file__).parent/'decomposition/_base.py',Path(sklearn.__file__).parent/'decomposition/_incremental_pca.py'];frozen={str(p.resolve()):sha(p)for p in files}
 with tempfile.TemporaryDirectory(prefix='fsklearn-ipca-probability-fit-')as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
  for seed,p,w,mode,method in itertools.product([7,77],[3,6,12],[0,1],[0,1,2],[0,1]):
   for k in [1,p]:
    rng=np.random.RandomState(seed);n=4*p+3;b=p+2;x=rng.normal(size=(n,p))*np.linspace(.7,2,p)+np.linspace(-3,1,p)
    model=IncrementalPCA(n_components=k,batch_size=b,whiten=bool(w))
    if mode==2:
     for i in range(0,n,b):model.partial_fit(x[i:i+b])
    else:model.fit(csr_matrix(x)if mode==1 else x)
    expected=model.get_covariance()if method==0 else model.get_precision()
    inp.write_text(f'{n} {p} {k} {b} {w} {mode} {method}\n'+' '.join(format(v,'.17g')for v in x.ravel(order='F'))+'\n')
    proc=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True);assert proc.returncode==0,(proc.stdout,proc.stderr)
    native=np.fromstring(out.read_text(),sep=' ').reshape((p,p),order='F');passed=np.allclose(native,expected,rtol=3e-8,atol=3e-8,equal_nan=True)
    records.append(dict(seed=seed,p=p,k=k,whiten=w,mode=mode,method=method,passed=bool(passed),maximum_error=float(np.max(abs(native-expected)))))
 assert frozen=={p:sha(p)for p in frozen};failures=[i for i,r in enumerate(records)if not r['passed']];args.report.write_text(json.dumps(dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n');print('Incremental probability fitted:',len(records),'cases; failures',failures);raise SystemExit(bool(failures))

if __name__=='__main__':main()
