"""Exact value and signed-zero comparison against pinned NumPy value sort."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np


def fixtures():
    for n in [*range(0,34),63,64,65,127,128,129,191,192,193,255,256,257,258,319,511,512,513,1023,1024,1025,4097]:
        for kind in range(9):
            rng=np.random.RandomState(173+n+kind)
            if kind==0:x=rng.normal(size=n)
            elif kind==1:x=np.resize(np.array([-0.,0.]),n)
            elif kind==2:x=rng.choice([-0.,0.,-1.,1.],n)
            elif kind==3:x=rng.choice([-0.,0.,np.nan,-np.inf,np.inf,-3.,7.],n)
            elif kind==4:x=np.full(n,-0.)
            elif kind==5:x=np.arange(n,dtype=float)[::-1].copy()
            elif kind==6:x=np.zeros(n);x[::17]=1.
            elif kind==7:x=np.zeros(n);x[::19]=-1.;x[::23]=2.
            else:x=rng.choice([-0.,0.,1.],n)
            yield x,dict(n=n,kind=kind)
    for seed in range(20):
        rng=np.random.RandomState(307+seed);n=int(rng.randint(300,20000))
        x=rng.choice([-0.,0.,1.,-1.,2.,np.inf,-np.inf,np.nan],n)
        yield x,dict(n=n,kind='large',seed=seed)


def run(executable,report):
    cases=list(fixtures());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__).resolve()]}
    with tempfile.TemporaryDirectory(prefix='fsklearn-value-sort-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        lines=[str(len(cases))]
        for x,_ in cases:
            lines.append(str(len(x)))
            if len(x):lines.append(' '.join(format(v,'.17g') for v in x))
        inp.write_text('\n'.join(lines)+'\n')
        p=subprocess.run([str(executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        assert p.returncode==0,(p.returncode,p.stdout,p.stderr)
        rows=out.read_text().splitlines();assert len(rows)==len(cases)*2
        records=[]
        for number,(x,config) in enumerate(cases):
            expected=np.sort(x);actual=np.fromstring(rows[2*number+1],sep=' ')
            differences=[]
            if int(rows[2*number])!=len(x) or not np.array_equal(actual,expected,equal_nan=True):differences.append('values')
            if actual.shape==expected.shape:
                zero=expected==0
                if not np.array_equal(np.signbit(actual[zero]),np.signbit(expected[zero])):differences.append('signed zeros')
            records.append(dict(case=number,config=config,differences=differences,expected=expected.tolist() if differences else None,
                actual=actual.tolist() if differences else None))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(numpy=np.__version__,configurations=len(cases),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('NumPy value sort:',len(cases),'cases; strict differences:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report))
