"""Typed-label and dense/raw-CSR mutual information against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.metrics import mutual_info_score
from compare_rand_scores import cases as label_cases,fixture as label_fixture,typed


def cases():
    for c in label_cases():yield dict(c,mode=0)
    for nr,nc,kind,pattern in itertools.product([0,1,2,3,9,17],[0,1,2,5,17],range(6),
            ['random','zero','negative','fractional','huge','nonfinite']):
        yield dict(mode=1,nr=nr,nc=nc,kind=kind,pattern=pattern)
    for nr,nc,pattern in itertools.product([0,1,2,9],[0,1,3,17],
            ['random','zero','negative','fractional','huge','nan','inf']):
        yield dict(mode=2,nr=nr,nc=nc,pattern=pattern)
    for table in [0,1,2,3]:
        for value in [2**31,2**32,2**40,2**53+1,2**62,2**63-1]:
            yield dict(mode=1,nr=2,nc=2,kind=1,pattern='exact',table=table,value=value)
    for mode in [3,4,5,6]:yield dict(mode=mode)


def fixture(c):
    mode=c['mode']
    if mode==0:
        y,p=label_fixture(c);ka=c['ka'];kb=c['kb'];a=typed(y,ka);b=typed(p,kb)
        if ka==20:a=y[:,None]
        if ka==21:b=p[:,None]
        if ka==22:a=1
        text=f'0 {len(y)} {len(p)} {ka} {kb}\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,p))+'\n'
        return text,lambda:mutual_info_score(a,b)
    if mode==6:
        return '6 0 0 0 0\n',lambda:mutual_info_score(1,[1],contingency=np.eye(2,dtype=int))
    if mode in [3,4,5]:
        table={3:None,4:[1,2],5:1}[mode]
        return f'{mode} 0 0 0 0\n',lambda:mutual_info_score(None,None,contingency=table)
    nr=c['nr'];nc=c['nc'];kind=c.get('kind',0);pattern=c['pattern'];rng=np.random.RandomState(37+nr*7+nc)
    if mode==1:
        values=rng.randint(0,10,(nr,nc)).astype(float)
        if pattern=='zero':values[:]=0
        if pattern=='negative':values-=4
        if pattern=='fractional':values+=rng.uniform(-.9,.9,(nr,nc))
        if pattern=='huge':values*=1.e20
        if pattern=='nonfinite' and values.size:values[0,0]=np.nan
        if pattern=='exact':
            q=c['value'];t=c['table'];values=np.array([[q,0],[0,q]],dtype=np.int64)
            if t==1:values[:]=q
            if t==2:values[0,1]=-q;values[1,1]=1
            if t==3:values[0,1]=1;values[1,0]=q-1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if kind==1:values=values.astype(np.int64)
            if kind==2:values=values.astype(np.float32)
            if kind==3:values=values.astype(bool)
            if kind==4:values=values.astype(np.int32)
            if kind==5:values=values.astype(complex)
        text=f'1 {nr} {nc} {kind} 0\n'
        for row in values:
            text+=' '.join(str(int(v)) if kind in [1,3,4] else f'{float(v.real):.17g}' for v in row)+'\n'
        return text,lambda:mutual_info_score([1,2,3],[[7,8]],contingency=values)
    pointers=[0];indices=[];data=[]
    for i in range(nr):
        count=0 if nc==0 else rng.randint(0,12)
        indices.extend(rng.randint(0,nc,count));data.extend(rng.randint(0,6,count));pointers.append(len(data))
    values=np.array(data,dtype=float)
    if pattern=='zero':values[:]=0
    if pattern=='negative':values-=3
    if pattern=='fractional':values+=rng.uniform(-.9,.9,len(values))
    if pattern=='huge':values*=1.e20
    if pattern in ['nan','inf'] and len(values):values[0]=np.nan if pattern=='nan' else np.inf
    sparse=csr_matrix((values,np.array(indices,dtype=np.int32),np.array(pointers,dtype=np.int32)),shape=(nr,nc))
    text=f'2 {nr} {nc} 0 {len(values)}\n'+' '.join(str(v+1) for v in pointers)+'\n'
    text+=' '.join(str(v+1) for v in indices)+'\n'+' '.join(f'{v:.17g}' for v in values)+'\n'
    return text,lambda:mutual_info_score(None,None,contingency=sparse)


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
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Mutual information:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        text,oracle=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        expected=error=native=None;diff=[]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');expected=float(oracle())
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            native=float(out.read_text())
            if not np.isclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('value')
            elif native==expected==0 and np.signbit(native)!=np.signbit(expected):diff.append('zero_sign')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'MI fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;nproot=Path(np.__file__).parent;scroot=Path(scipy.__file__).parent
    sources=[skroot/'metrics/cluster/_supervised.py',skroot/'preprocessing/_label.py',skroot/'utils/validation.py',
             *nproot.glob('_core/_multiarray_umath*.pyd'),*scroot.glob('sparse/_sparsetools*.pyd'),
             scroot/'sparse/_extract.py',scroot/'sparse/_compressed.py']
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Mutual information:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
