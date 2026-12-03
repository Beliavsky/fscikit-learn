"""Stored-entry CSR kernel arithmetic versus sklearn, without canonicalizing fixtures."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn, scipy
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import pairwise_kernels

def raw(rng, n, p, layout):
    data=[]; indices=[]; ptr=[0]
    for i in range(n):
        for j in rng.permutation(p):
            if rng.rand()<.55: continue
            value=rng.normal()
            parts=[value] if layout==0 else [value*.6, value*.4, 0.]
            if layout==2: parts=[1.e16, value, -1.e16, value*.1]
            data.extend(parts); indices.extend([j]*len(parts))
        ptr.append(len(data))
    return csr_matrix((data,indices,ptr),shape=(n,p))

def encode(a):
    line=lambda v:' '.join(format(float(x),'.17g') for x in v)+'\n'
    return (f'{a.shape[0]} {a.shape[1]} {a.nnz}\n'+
            ' '.join(str(int(x)+1) for x in a.indptr)+'\n'+
            ' '.join(str(int(x)+1) for x in a.indices)+'\n'+line(a.data))

def fixtures():
    for seed,(n,m,p),layout,mode,metric in itertools.product(
            [7,42,179],[(1,1,1),(3,4,7),(7,5,31)],range(3),range(3),
            ['linear','poly','polynomial','rbf','sigmoid','cosine']):
        rng=np.random.RandomState(seed)
        x=raw(rng,n,p,layout); y=raw(rng,m,p,layout)
        yield dict(seed=seed,n=n,m=m,p=p,layout=layout,mode=mode,metric=metric),x,y
    # Explicit zeros, empty rows and tiny/overflowing stored values are distinct
    # from dense evaluation: absent entries are never multiplied by NaN/Inf.
    for scale,metric,mode in itertools.product([0.,1.e-200,1.e-150,1.e150,1.e200],
            ['linear','poly','rbf','sigmoid','cosine'],range(3)):
        rng=np.random.RandomState(97);x=raw(rng,4,7,1);y=raw(rng,3,7,1)
        x.data*=scale;y.data*=scale
        yield dict(scale=scale,metric=metric,mode=mode),x,y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    cases=list(fixtures());payload=str(len(cases))+'\n';expected=[]
    for c,x,y in cases:
        payload+=f"{c['metric']} {c['mode']}\n"+encode(x)+encode(y)
        ref=None if c['mode']==1 else x if c['mode']==2 else y
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            expected.append(pairwise_kernels(x,ref,metric=c['metric'],gamma=.4,
                            degree=2.,coef0=.3,filter_params=True))
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    binary_hash=digest(args.executable)
    run=subprocess.run([str(args.executable.resolve())],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr[-2000:])
    lines=run.stdout.splitlines();assert len(lines)==2*len(cases),len(lines)
    records=[];groups=0
    for i,((c,x,y),ref) in enumerate(zip(cases,expected)):
        shape=tuple(map(int,lines[2*i].split()));assert shape==ref.shape,(c,shape,ref.shape)
        actual=np.fromstring(lines[2*i+1],sep=' ').reshape(shape,order='F')
        # Sparse product reduction order should agree exactly. Transcendental
        # functions can differ by a few ulps across NumPy and the C runtime.
        exact=c['metric']=='linear'
        same=np.array_equal(actual,ref,equal_nan=True) if exact else np.allclose(actual,ref,rtol=3.e-14,atol=3.e-15,equal_nan=True)
        records.append(dict(config=c,passed=bool(same),exact=exact,
                            source=ref.tolist(),native=actual.tolist()))
        groups+=ref.size
    assert digest(args.executable)==binary_hash
    root=Path(sklearn.__file__).parent;sr=Path(scipy.__file__).parent
    sources=[root/'metrics/pairwise.py',sr/'sparse/_compressed.py',sr/'sparse/_sparsetools.cp313-win_amd64.pyd']
    report=dict(verification_complete=all(r['passed'] for r in records),fixtures=len(records),values=groups,
                failures=[i for i,r in enumerate(records) if not r['passed']],sklearn=sklearn.__version__,scipy=scipy.__version__,
                executable_sha256=binary_hash,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                source_sha256={str(p):digest(p) for p in sources},validator_sha256=digest(__file__),records=records)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('Stored CSR kernel products:',len(records),'fixtures,',groups,'values; failures:',report['failures'][:30],flush=True)
    raise SystemExit(not report['verification_complete'])

if __name__=='__main__':main()
