"""Pinned sklearn CSC medians, raw duplicate semantics and signed zeros."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csc_matrix,csc_array
from sklearn.utils.sparsefuncs import csc_median_axis_0


def fixtures():
    for n,kind,array in itertools.product([0,1,2,3,4,5,8,9,16,17,31,64,65,129,257,513,2000000000],range(8),range(2)):
        rng=np.random.RandomState(221+min(n,1000)+kind);p=4 if kind else 0
        ptr=[0];indices=[];data=[]
        for j in range(p):
            if n==0:count=0
            elif n>10000:count=3+j
            elif kind==1:count=n
            elif kind==2:count=max(0,n//2-1)
            elif kind==3:count=n+3
            elif kind==4:count=n
            elif kind==5:count=n
            else:count=int(rng.randint(2*n+1))
            indices.extend(rng.randint(n,size=count).tolist() if n else [])
            if kind==1:values=rng.normal(size=count)
            elif kind==2:values=np.resize(np.array([np.nan,-3.,7.]),count)
            elif kind==3:values=rng.choice([-7.,-1.,-0.,0.,2.,8.],count)
            elif kind==4:values=np.resize(np.array([-0.,0.]),count)
            elif kind==5:values=np.full(count,np.finfo(float).max if j%2 else -np.finfo(float).max)
            else:values=rng.choice([-0.,0.,np.nan,np.inf,-np.inf,-3.,7.,np.nextafter(0.,1.)],count)
            data.extend(values.tolist());ptr.append(len(data))
        x=(csc_array if array else csc_matrix)((data,indices,ptr),shape=(n,p))
        if kind==7 and n:
            x.indices=np.r_[x.indices,0,n-1].astype(x.indices.dtype);x.data=np.r_[x.data,np.nan,-0.]
        yield x,dict(rows=n,columns=p,kind=kind,array=bool(array))


def run(executable,report):
    import sklearn,scipy,sklearn.utils.sparsefuncs as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__).resolve(),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-csc-median-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        for number,(x,config) in enumerate(fixtures()):
            n,p=x.shape;rows=[f'{n} {p} {len(x.data)}',' '.join(map(str,x.indptr+1))]
            if len(x.data):rows+=[' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
            inp.write_text('\n'.join(rows)+'\n');before=(x.indptr.copy(),x.indices.copy(),x.data.view(np.uint64).copy())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');expected=csc_median_axis_0(x)
            assert all(np.array_equal(a,b) for a,b in zip(before,(x.indptr,x.indices,x.data.view(np.uint64))))
            native=subprocess.run([str(executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];actual=None
            if native.returncode:differences.append('native execution')
            else:
                values=np.fromstring(out.read_text(),sep=' ');actual=values[1:]
                if values[0]!=p or not np.array_equal(actual,expected,equal_nan=True):differences.append('medians')
                if actual.shape==expected.shape:
                    zero=expected==0
                    if not np.array_equal(np.signbit(actual[zero]),np.signbit(expected[zero])):differences.append('signed zeros')
            records.append(dict(case=number,config=config,slots=len(x.data),expected=expected.tolist(),actual=None if actual is None else actual.tolist(),
                differences=differences,source_warnings=[str(t.message) for t in caught],stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']]
    result=dict(configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,
        versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(result,indent=2)+'\n')
    print('CSC median:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report))
