"""Typed cluster counts, sparse contingency outputs and entropy vs sklearn."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics.cluster import contingency_matrix,pair_confusion_matrix,entropy
from sklearn.metrics import fowlkes_mallows_score
from compare_rand_scores import fixture as label_fixture,typed as simple_typed


def cases():
    kinds=[(0,0),(1,0),(0,1),(1,1),(2,3),(3,2),(4,5),(5,4),(6,1),(1,6),(5,6),(6,5)]
    for seed,n,pattern,kinds_,metric in itertools.product([13,82],[0,1,7,31,129],
            ['random','perfect','noise'],kinds,range(6)):
        yield dict(seed=seed,n=n,pattern=pattern,ka=kinds_[0],kb=kinds_[1],metric=metric)
    for n,kind,metric in itertools.product([0,1,7],range(7,17),range(6)):
        yield dict(n=n,ka=kind,kb=0,metric=metric)
    for n,m,kind in itertools.product([0,1,2],[0,1,3],[0,1,2,5,6,10,12,14]):
        yield dict(n=n,m=m,ka=kind,kb=0,metric=6)
    for n,kind,metric in itertools.product([0,1,7],[20,21,22],range(6)):
        yield dict(n=n,ka=kind,kb=0,metric=metric)
    for n,metric in itertools.product([0,1,7],range(5)):
        yield dict(n=n,m=n+1,ka=0,kb=0,metric=metric)
    for eps,metric in itertools.product([-1.,float('nan'),float('inf'),0.,1.e-12,.5],[1,7]):
        yield dict(n=7,ka=1,kb=2,metric=metric,eps=eps)
    for pattern,metric in itertools.product(['random','one','unique','independent'],[2,3,4,5]):
        yield dict(n=70000,pattern=pattern,ka=0,kb=0,metric=metric)


def typed(values,kind):
    if kind in [11,12,13,16]:
        z=values.astype(complex)+1j*np.fmod(values,3)
        if kind in [12,16]:
            if len(z):z[0]=complex(1,np.nan)
            if len(z)>1:z[1]=complex(np.nan,2)
        return z.astype(np.complex64) if kind in [13,16] else z
    if kind in [14,15]:
        z=values.astype(float)+.5
        for i,v in enumerate([np.nan,-np.inf,np.inf,-0.,0.]):
            if len(z)>i:z[i]=v
        return z.astype(np.float32) if kind==15 else z
    return simple_typed(values,kind)


def fixture(c):
    metric=c['metric'];n=c['n'];m=c.get('m',n);ka=c['ka'];kb=c['kb'];eps=c.get('eps',.25)
    if metric==6:y=np.arange(n*m)%4;p=np.arange(m)%3
    else:y,p=label_fixture(c)
    a=typed(y,ka);b=typed(p,kb)
    if ka==20:a=y[:,None]
    if ka==21:b=p[:,None]
    if ka==22:a=1
    text=f'{metric} {n} {m} {ka} {kb} {eps:.17g}\n'+' '.join(map(str,y))+'\n'+' '.join(map(str,p))+'\n'
    def oracle():
        if metric in [0,1]:
            table=contingency_matrix(a,b,**({'eps':eps} if metric==1 else {}))
            return dict(shape=list(table.shape),data=table.ravel(order='F').tolist())
        if metric in [2,7]:
            table=contingency_matrix(a,b,sparse=True,**({'eps':eps} if metric==7 else {}))
            return dict(shape=list(table.shape),indptr=(table.indptr+1).tolist(),
                        indices=(table.indices+1).tolist(),data=table.data.tolist())
        if metric==3:
            table=pair_confusion_matrix(a,b);return dict(shape=[2,2],data=table.ravel(order='F').tolist())
        if metric==4:return float(fowlkes_mallows_score(a,b,sparse=kb%2==1))
        if metric==5:return float(entropy(a))
        return float(entropy(a.reshape((n,m),order='F')))
    return text,oracle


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
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Cluster label counts:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        text,oracle=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        expected=error=native=None;diff=[]
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');expected=oracle()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            if isinstance(expected,dict):
                native={}
                for line in out.read_text().splitlines():
                    key,*values=line.split()
                    native[key]=[float(v) for v in values] if key=='data' and c['metric'] not in [0,3] else [int(v) for v in values]
                if native.keys()!=expected.keys():diff.append('keys')
                for key,want in expected.items():
                    actual=native.get(key,[])
                    if key=='data' and c['metric']==1:
                        if not np.array_equal(actual,want,equal_nan=True):diff.append(key)
                    elif not np.array_equal(actual,want):diff.append(key)
            else:
                native=float(out.read_text())
                if not np.isclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('value')
                elif native==expected==0 and np.signbit(native)!=np.signbit(expected):diff.append('zero_sign')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'cluster-label fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;nproot=Path(np.__file__).parent;scroot=Path(scipy.__file__).parent
    sources=[skroot/'metrics/cluster/_supervised.py',skroot/'preprocessing/_label.py',skroot/'utils/validation.py',
             *nproot.glob('_core/_multiarray_umath*.pyd'),*scroot.glob('sparse/_sparsetools*.pyd'),
             scroot/'sparse/_coo.py',scroot/'sparse/_compressed.py']
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Cluster label counts:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
