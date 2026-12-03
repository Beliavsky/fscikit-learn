"""Raw CSR/dense products in both orientations versus sklearn, including cancellation."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics.pairwise import pairwise_kernels
from compare_kernel_csr_products import raw,encode

def fixtures():
    for seed,(n,m,p),layout,mode,orientation,metric in itertools.product(
            [7,42,179],[(1,1,1),(3,4,7),(7,5,31),(2,3,129)],range(3),range(2),range(2),
            ['linear','poly','polynomial','rbf','sigmoid','cosine']):
        rng=np.random.RandomState(seed);x=raw(rng,n,p,layout);y=raw(rng,m,p,layout)
        if mode:y=x.copy()
        yield dict(seed=seed,n=n,m=m,p=p,layout=layout,mode=mode,orientation=orientation,metric=metric),x,y
    for scale,metric,mode,orientation in itertools.product(
            [0.,1.e-200,1.e-150,1.e150,1.e200],['linear','poly','rbf','sigmoid','cosine'],range(2),range(2)):
        rng=np.random.RandomState(97);x=raw(rng,4,7,1);y=raw(rng,3,7,1)
        x.data*=scale;y.data*=scale
        if mode:y=x.copy()
        yield dict(scale=scale,metric=metric,mode=mode,orientation=orientation),x,y

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    cases=list(fixtures());payload=str(len(cases))+'\n';expected=[]
    for c,x,y in cases:
        payload+=f"{c['metric']} {c['orientation']}\n"+encode(x)+encode(y)
        left,right=(x,y.toarray()) if c['orientation']==0 else (x.toarray(),y)
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            expected.append(pairwise_kernels(left,right,metric=c['metric'],gamma=.4,
                                             degree=2.,coef0=.3,filter_params=True))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    binary_hash=sha(args.executable)
    run=subprocess.run([str(args.executable.resolve())],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr[-2000:])
    lines=run.stdout.splitlines();assert len(lines)==2*len(cases),len(lines)
    records=[];values=0
    for i,((c,_,_),ref) in enumerate(zip(cases,expected)):
        shape=tuple(map(int,lines[2*i].split()));assert shape==ref.shape,(c,shape,ref.shape)
        actual=np.fromstring(lines[2*i+1],sep=' ').reshape(shape,order='F');exact=c['metric']=='linear'
        masks=all(np.array_equal(f(actual),f(ref)) for f in [np.isnan,np.isposinf,np.isneginf])
        equal=np.array_equal(actual,ref,equal_nan=True) if exact else np.allclose(actual,ref,rtol=3.e-14,atol=3.e-15,equal_nan=True)
        records.append(dict(config=c,passed=bool(equal and masks),exact=exact,
                            source=ref.tolist(),native=actual.tolist()))
        values+=ref.size
    assert sha(args.executable)==binary_hash
    sr=Path(scipy.__file__).parent;sk=Path(sklearn.__file__).parent
    sources=[sk/'metrics/pairwise.py',sr/'sparse/_base.py',sr/'sparse/_compressed.py',sr/'sparse/_sparsetools.cp313-win_amd64.pyd']
    result=dict(verification_complete=all(r['passed'] for r in records),fixtures=len(records),values=values,
                failures=[i for i,r in enumerate(records) if not r['passed']],sklearn=sklearn.__version__,scipy=scipy.__version__,
                executable_sha256=binary_hash,input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                source_sha256={str(p):sha(p) for p in sources},validator_sha256=sha(__file__),
                fixture_helper_sha256=sha(Path(__file__).with_name('compare_kernel_csr_products.py')),records=records)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Mixed CSR/dense kernels:',len(records),'fixtures,',values,'values; failures:',result['failures'][:30],flush=True)
    raise SystemExit(not result['verification_complete'])

if __name__=='__main__':main()
