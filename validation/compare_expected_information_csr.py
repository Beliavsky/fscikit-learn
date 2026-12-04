"""Valid integral raw-CSR expected MI versus the sklearn 1.6.1 helper."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.metrics.cluster import expected_mutual_information


def cases():
    for seed,nr,nc,pattern in itertools.product([13,31,82],[1,2,3,9,17],[1,2,5,17],
            ['random','zero','one_row','one_column','diagonal','duplicates']):
        yield dict(seed=seed,nr=nr,nc=nc,pattern=pattern)
    for nr,nc,n in itertools.product([2,3,7],[2,5,17],[2,7,31,129,999,1000,1001,10000]):
        yield dict(seed=37,nr=nr,nc=nc,n=n,pattern='mass')


def fixture(c):
    nr=c['nr'];nc=c['nc'];rng=np.random.RandomState(c['seed']);pattern=c['pattern']
    table=rng.randint(0,7,(nr,nc)).astype(np.int64)
    if pattern=='zero':table[:]=0
    if pattern=='one_row':table[1:]=0
    if pattern=='one_column':table[:,:-1]=0
    if pattern=='diagonal':table=np.eye(nr,nc,dtype=np.int64)*2
    if pattern=='mass':
        table[:]=0;np.add.at(table,(rng.randint(0,nr,c['n']),rng.randint(0,nc,c['n'])),1)
    pointers=[0];indices=[];data=[]
    for i,row in enumerate(table):
        entries=[]
        for j,value in enumerate(row):
            if value:
                if pattern=='duplicates':entries.extend([(j,int(value)//2),(j,int(value)-int(value)//2)])
                else:entries.append((j,int(value)))
        if i%2==0:entries.append((nc-1,0))
        rng.shuffle(entries)
        indices.extend(j for j,v in entries);data.extend(v for j,v in entries);pointers.append(len(data))
    sparse=csr_matrix((np.array(data,dtype=float),np.array(indices,dtype=np.int32),np.array(pointers,dtype=np.int32)),shape=(nr,nc))
    n=int(table.sum());text=f'{nr} {nc} {len(data)} {n}\n'+' '.join(str(v+1) for v in pointers)+'\n'
    text+=' '.join(str(v+1) for v in indices)+'\n'+' '.join(str(v) for v in data)+'\n'
    return text,sparse,n


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(a.executable);configs=list(cases())
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),'--report',str(report),
                '--start',str(start),'--stop',str(min(start+width,len(configs)))],stdin=subprocess.DEVNULL)
            r=json.loads(report.read_text());assert p.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==digest and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        result=dict(parts[0],records=records,configurations=len(records),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
        print('CSR expected information:',len(records),result['failures'],flush=True);raise SystemExit(bool(result['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        text,sparse,n=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        with warnings.catch_warnings():warnings.simplefilter('ignore');expected=float(expected_mutual_information(sparse,n))
        p=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        native=float(out.read_text()) if p.returncode==0 else None;differences=[]
        if p.returncode!=0:differences.append('exit')
        elif not np.isclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):differences.append('value')
        elif native==expected==0 and np.signbit(native)!=np.signbit(expected):differences.append('zero_sign')
        records.append(dict(index=index,config=c,input=text,expected=expected,native=native,returncode=p.returncode,
                            stdout=p.stdout,stderr=p.stderr,differences=differences))
        if index%500==0:print(index,'/',len(configs),'CSR EMI fixtures',flush=True)
    sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent;np_root=Path(np.__file__).parent
    files=[*sk.glob('metrics/cluster/_expected_mutual_info_fast*.pyd'),sc/'sparse/_compressed.py',sc/'sparse/_base.py',
        *sc.glob('sparse/_sparsetools*.pyd'),*sc.glob('special/_special_ufuncs*.pyd'),*np_root.glob('_core/_multiarray_umath*.pyd')]
    assert sha(a.executable)==digest
    result=dict(configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']],
        sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,numerical_certificates=0,
        executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('CSR expected information:',len(records),result['failures'],flush=True)
    raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
