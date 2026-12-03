"""Dense kernel normalization, self-transpose products and cancellation versus sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from compare_kernel_dispatch import fixture,wire,expected,metadata,provenance

def fixtures():
    shapes=[(1,1,1),(1,3,7),(3,1,17),(3,4,3),(7,5,17),(3,4,33),
            (17,13,129),(33,35,17),(41,37,33),(65,61,129),(193,197,17),
            (3,4,383),(3,4,384),(3,4,385),(3,4,769)]
    for seed,(n,m,p),mode,metric in itertools.product([7,42],shapes,range(3),
            ['linear','cosine','rbf','poly','sigmoid']):
        rng=np.random.RandomState(seed);x=rng.normal(size=(n,p));y=rng.normal(size=(m,p))
        yield fixture(metric,x,y,mode=mode,tag=f'seed{seed}-shape{n}-{m}-{p}')
    for seed,n,p,scale,metric,near in itertools.product([7,42],[1,3,7],[3,7,17,33],
            [1.e4,1.e7],['rbf','cosine'],range(2)):
        rng=np.random.RandomState(seed);x=rng.normal(size=(n,p))*scale;y=x.copy()
        if near:y[:,0]=np.nextafter(y[:,0],np.inf)
        yield fixture(metric,x,y,gamma=.4 if metric=='rbf' else None,tag=f'cancellation-{seed}-{scale}-{near}')
    for (n,m,p),scale,mode,metric in itertools.product([(1,1,1),(3,4,7),(7,5,33)],
            [1.e-200,1.e-150,1.e-16,1.e150,1.e200,1.e308],range(3),['rbf','cosine','linear']):
        rng=np.random.RandomState(97);x=rng.uniform(-1,1,size=(n,p))*scale;y=rng.uniform(-1,1,size=(m,p))*scale
        yield fixture(metric,x,y,mode=mode,tag=f'extreme-{scale}')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    cases=list(fixtures());references=[expected(c)[0] for c in cases]
    payload=str(len(cases))+'\n'+''.join(wire(c,i) for i,c in enumerate(cases))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(args.executable)
    run=subprocess.run([str(args.executable.resolve())],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr[-2000:])
    lines=run.stdout.splitlines();assert len(lines)==2*len(cases),len(lines)
    records=[];failures=[];values=0;exact_values=0
    for i,(c,ref) in enumerate(zip(cases,references)):
        head=list(map(int,lines[2*i].split()));assert head==[i,1,1,*ref.shape],(i,head)
        native=np.fromstring(lines[2*i+1],sep=' ').reshape(ref.shape,order='F')
        masks=all(np.array_equal(f(native),f(ref)) for f in [np.isnan,np.isposinf,np.isneginf])
        finite=np.isfinite(ref);equal=np.isclose(native[finite],ref[finite],rtol=3.e-14,atol=3.e-15)
        exact=int(np.sum(native[finite]==ref[finite]));exact_values+=exact;values+=ref.size
        difference=np.abs(native[finite]-ref[finite]);scaled=difference/np.maximum(1.,np.abs(ref[finite]))
        r=dict(config=metadata(c),shape=list(ref.shape),passed=bool(masks and np.all(equal)),
               exact_finite_values=exact,finite_values=int(finite.sum()),
               max_scaled_error=float(scaled.max(initial=0)),masks=masks,
               source_sha256=hashlib.sha256(ref.tobytes()).hexdigest())
        records.append(r)
        if not r['passed']:
            failures.append(dict(index=i,**r,source=ref.ravel()[:100].tolist(),native=native.ravel()[:100].tolist()))
    assert sha(args.executable)==binary_hash
    result=dict(verification_complete=not failures,fixtures=len(cases),values=values,exact_finite_values=exact_values,
                failures=failures,records=records,executable_sha256=binary_hash,upstream=provenance(),
                validator_sha256=sha(__file__),fixture_helper_sha256=sha(Path(__file__).with_name('compare_kernel_dispatch.py')),
                input_sha256=hashlib.sha256(payload.encode()).hexdigest())
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Dense kernel rounding:',len(cases),'fixtures,',values,'values;',len(failures),'failures;',exact_values,'exact finite values',flush=True)
    print('Failure indices:',[r['index'] for r in failures[:30]],flush=True)
    raise SystemExit(bool(failures))

if __name__=='__main__':main()
