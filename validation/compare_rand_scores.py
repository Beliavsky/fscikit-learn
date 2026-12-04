"""Rand/adjusted Rand reference validation with typed and large partitions."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics import rand_score,adjusted_rand_score


def cases():
    kinds=[(0,0),(1,0),(0,1),(1,1),(2,3),(3,2),(4,5),(5,4),(6,1),(1,6),(5,6),(6,5)]
    for seed,n,pattern,kind in itertools.product([13,31,82],[0,1,2,4,7,31,129,513],
            ['random','one','unique','perfect','independent','noise'],kinds):
        yield dict(seed=seed,n=n,pattern=pattern,ka=kind[0],kb=kind[1])
    for n,pattern in itertools.product([70000,100000],['random','one','unique','perfect','independent','near_perfect']):
        yield dict(n=n,pattern=pattern,ka=0,kb=0)
    for n,kind in itertools.product([0,1,7],[7,8,9,10,20,21,22]):
        yield dict(n=n,ka=kind,kb=0)
    for n in [0,1,7]:yield dict(n=n,m=n+1,ka=0,kb=0)


def fixture(c):
    n=c['n'];m=c.get('m',n);rng=np.random.RandomState(c.get('seed',31))
    a=rng.randint(0,7,n);b=rng.randint(0,9,m);pattern=c.get('pattern')
    if pattern=='one':a[:]=3;b[:]=4
    if pattern=='unique':a=np.arange(n);b=np.arange(m)[::-1]
    if pattern=='perfect':b=a.copy()*3
    if pattern=='independent':a=np.arange(n)%2;b=(np.arange(m)//2)%2
    if pattern=='noise':a-=1;b-=1
    if pattern=='near_perfect':b=a.copy();b[0]=(b[0]+1)%7
    return a,b


def typed(y,k):
    if k==1:return np.iinfo(np.int64).max-np.int64(1000000000)+y.astype(np.int64)
    if k==2:return y*.5+3.25
    if k==3:return y.astype(np.float32)*np.float32(.5)
    if k==4:return y!=0
    if k==5:return np.array([f'cluster{i}' for i in y],dtype=str)
    if k==6:return np.array(['a'*(1+abs(i)%4) for i in y],dtype=str)
    if k in [7,8,9]:
        z=y.astype(float)
        if len(z):z[0]={7:np.nan,8:np.inf,9:-np.inf}[k]
        return z
    if k==10:return y.astype(complex)
    return y


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);ap.add_argument('--limit',type=int)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(a.executable)
    configs=list(cases())
    if a.limit:configs=configs[:a.limit]
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                 '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))]
            if a.limit:cmd+=['--limit',str(a.limit)]
            proc=subprocess.run(cmd,stdin=subprocess.DEVNULL);r=json.loads(report.read_text())
            assert proc.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==binary_hash and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        report=dict(parts[0],records=records,configurations=len(records),accepted=sum(p['accepted'] for p in parts),
                    paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==binary_hash
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Rand scores:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        y,p=fixture(c);ka=c['ka'];kb=c['kb']
        text=f'{len(y)} {len(p)} {ka} {kb}\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,p))+'\n'
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        t=typed(y,ka);z=typed(p,kb)
        if ka==20:t=y[:,None]
        if ka==21:z=p[:,None]
        if ka==22:t=1
        expected=error=native=None;diff=[]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                expected=[float(rand_score(t,z)),float(adjusted_rand_score(t,z))]
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            native=np.loadtxt(out,ndmin=1).tolist()
            if not np.allclose(native,expected,rtol=2e-15,atol=2e-15,equal_nan=True):diff.append('value')
            elif any(v==w==0 and np.signbit(v)!=np.signbit(w) for v,w in zip(native,expected)):diff.append('zero_sign')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'Rand fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;nproot=Path(np.__file__).parent;scroot=Path(scipy.__file__).parent
    sources=[skroot/'metrics/cluster/_supervised.py',skroot/'preprocessing/_label.py',skroot/'utils/validation.py',
             *nproot.glob('_core/_multiarray_umath*.pyd'),*scroot.glob('sparse/_sparsetools*.pyd')]
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Rand scores:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
