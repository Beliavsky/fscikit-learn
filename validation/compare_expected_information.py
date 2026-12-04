"""Strict mixed-gamma EMI and degenerate AMI checks without certificates."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics import adjusted_mutual_info_score,normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix,expected_mutual_information


def cases():
    for seed,n,pattern in itertools.product([13,31,82],[0,1,2,3,7,16,31,64,127,257],
            ['random','unique','unique_true','unique_pred','perfect','imbalanced']):
        yield dict(seed=seed,n=n,pattern=pattern)
    for seed,n,rows,cols in itertools.product([13,82],[0,2,7,31,129,999,1000,1001,10000],[1,2,5],[1,3,7]):
        yield dict(seed=seed,n=n,rows=rows,cols=cols,manual=True)
    for seed,n,pattern in itertools.product([13,82],[513,999,1000,1001],['unique','unique_true','unique_pred']):
        yield dict(seed=seed,n=n,pattern=pattern)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);records=[]
    methods=['min','geometric','arithmetic','max']
    for index,c in enumerate(cases()):
        rng=np.random.RandomState(c['seed']);n=c['n']
        if c.get('manual'):
            rows=c['rows'];cols=c['cols'];counts=np.zeros((rows,cols),dtype=np.int64)
            if n:
                y=rng.randint(0,rows,n);p=rng.randint(0,cols,n)
                np.add.at(counts,(y,p),1)
            text=f'1 {n} {rows} {cols}\n'+'\n'.join(' '.join(map(str,row)) for row in counts)+'\n'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');expected=[float(expected_mutual_information(counts,n))]*9
        else:
            y=rng.randint(0,7,n);p=rng.randint(0,9,n);pattern=c['pattern']
            if pattern in ['unique','unique_true']:y=np.arange(n)
            if pattern in ['unique','unique_pred']:p=np.arange(n)[::-1]
            if pattern=='perfect':p=y*3+2
            if pattern=='imbalanced':
                y[:]=0;p[:]=0;y[-min(3,n):]=np.arange(min(3,n));p[-min(4,n):]=np.arange(min(4,n))
            text=f'0 {n} 0 0\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,p))+'\n'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                expected=[float(adjusted_mutual_info_score(y,p,average_method=m)) for m in methods]
                expected += [float(normalized_mutual_info_score(y,p,average_method=m)) for m in methods]
                expected += [float(expected_mutual_information(contingency_matrix(y,p),n)) if n else 0.]
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        native=np.loadtxt(out,ndmin=1).tolist() if proc.returncode==0 else None
        differences=[]
        if proc.returncode!=0:differences.append('exit')
        elif not np.allclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):differences.append('value')
        elif any(x==y==0 and np.signbit(x)!=np.signbit(y) for x,y in zip(native,expected)):differences.append('zero_sign')
        records.append(dict(config=c,input=text,expected=expected,native=native,returncode=proc.returncode,
                            stdout=proc.stdout,stderr=proc.stderr,differences=differences))
        if index%100==0:print(index,'mixed-gamma EMI/AMI fixtures',flush=True)
    sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent
    files=[sk/'metrics/cluster/_supervised.py',*sk.glob('metrics/cluster/_expected_mutual_info_fast*.pyd'),
           sc/'special/xsf/cephes/gamma.h',*sc.glob('special/_special_ufuncs*.pyd')]
    assert sha(a.executable)==digest;failures=[i for i,r in enumerate(records) if r['differences']]
    a.report.write_text(json.dumps(dict(passed=not failures,configurations=len(records),records=records,failures=failures,
        sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,numerical_certificates=0,
        executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files}),indent=2)+'\n')
    print('Expected information:',len(records),'fixtures;',len(failures),'failures',flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
