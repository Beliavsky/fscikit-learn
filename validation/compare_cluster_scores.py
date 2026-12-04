"""Calinski-Harabasz/Davies-Bouldin geometry and labels against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.metrics import calinski_harabasz_score,davies_bouldin_score


def cases():
    for seed,n,p,metric,label_kind in itertools.product([13,31,82],[7,31,129],[1,2,9,17],[0,1],range(8)):
        yield dict(seed=seed,n=n,p=p,metric=metric,label_kind=label_kind)
    for pattern,n,p,metric,label_kind in itertools.product(
            ['zero','constant','separated','coincident','singleton','one','unique','noise','duplicate','axis_zero'],
            [4,7,31],[1,3,9],[0,1],[0,1,6,7]):
        yield dict(n=n,p=p,metric=metric,label_kind=label_kind,pattern=pattern)
    for offset,scale,n,p,metric in itertools.product([0.,1.e6,1.e12,-1.e12,1.e150,1.e308],
                                                    [0.,1.e-15,1.e-9,1.e-7,1.,1.e50,1.e150],
                                                    [7,31],[1,2,9],[0,1]):
        yield dict(n=n,p=p,metric=metric,offset=offset,scale=scale)
    for n,p,metric,label_kind in itertools.product([0,1,2,7],[1,3],[0,1],[8,9,10]):
        yield dict(n=n,p=p,metric=metric,label_kind=label_kind)
    for nonfinite,metric,p in itertools.product(['nan','inf','negative_inf'],[0,1],[1,3]):
        yield dict(n=7,p=p,metric=metric,nonfinite=nonfinite)
    for metric in [0,1]:yield dict(n=7,p=3,metric=metric,short_labels=True)


def fixture(c):
    n,p=c['n'],c['p'];rng=np.random.RandomState(c.get('seed',31));x=rng.normal(size=(n,p))*.4
    labels=np.arange(n)%min(3,max(1,n-1));pattern=c.get('pattern')
    if pattern=='zero':x[:]=0
    if pattern=='constant':x[:]=2.5
    if pattern=='separated':x+=labels[:,None]*5
    if pattern=='coincident':
        # Every cluster has a duplicate +/- pair and a shared zero centroid.
        labels=np.arange(n)//2;x[:]=0
        for i in range(0,n-1,2):x[i]=1;x[i+1]=-1
    if pattern=='singleton':labels[:]=1;labels[0]=0
    if pattern=='one':labels[:]=0
    if pattern=='unique':labels=np.arange(n)
    if pattern=='noise':labels=labels*7-1
    if pattern=='duplicate':x=np.repeat(np.arange(p)[None,:],n,axis=0).astype(float);x[labels==0]=0
    if pattern=='axis_zero':x[:,0]=0
    x=x*c.get('scale',1.)+c.get('offset',0.)
    if c.get('nonfinite'):x[-1,0]={'nan':np.nan,'inf':np.inf,'negative_inf':-np.inf}[c['nonfinite']]
    if c.get('short_labels'):labels=labels[:-1]
    return x,labels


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
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Cluster scores:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        x,labels=fixture(c);n,p=x.shape;kind=c.get('label_kind',0);metric=c['metric']
        text=f'{n} {p} {len(labels)} {kind} {metric}\n'
        text+='\n'.join(' '.join(f'{v:.17g}' for v in row) for row in x)+'\n'+' '.join(map(str,labels))+'\n'
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        y=labels
        if kind==1:y=9007199254740991+labels.astype(np.int64)
        if kind==2:y=labels*.5+3.25
        if kind==3:y=labels.astype(np.float32)*np.float32(.5)
        if kind==4:y=labels!=0
        if kind==5:y=np.array([f'cluster{i}' for i in labels])
        if kind==6:y=np.array(['a'*(1+abs(i)%4) for i in labels])
        if kind==7:y=labels[:,None]
        if kind==8:
            y=labels.astype(float)
            if len(y):y[0]=np.nan
        if kind==9:y=labels.astype(complex)
        if kind==10:y=np.column_stack([labels,labels])
        expected=error=native=None;diff=[]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                expected=float((calinski_harabasz_score if metric==0 else davies_bouldin_score)(x,y))
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            native=float(out.read_text())
            if not np.isclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('value')
            elif native==0 and expected==0 and np.signbit(native)!=np.signbit(expected):diff.append('zero_sign')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'cluster-score fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;nproot=Path(np.__file__).parent;scroot=Path(scipy.__file__).parent
    sources=[skroot/'metrics/cluster/_unsupervised.py',skroot/'metrics/pairwise.py',skroot/'preprocessing/_label.py',
             skroot/'utils/validation.py',*nproot.glob('_core/_multiarray_umath*.pyd'),*nproot.parent.glob('numpy.libs/*.dll'),
             *scroot.glob('spatial/_distance*.pyd')]
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Cluster scores:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
